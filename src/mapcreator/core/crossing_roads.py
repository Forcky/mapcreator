"""Roads crossing the route without meeting it, drawn: the road under the route's own bridge, and a road's bridge over
the route with its approaches (`core.crossings` lists them in `01_route/crossings.json`).

The maintainer's answers to the flyovers research (17 Nov 2026):

- **A road under the route's bridge** (Q6, "yes"): its surface, verges and skirt from the DEM for REACH_M either side of
  the route's deck, as its own ribbon with the terrain cut round it, like a side road's stub (`core.stubs`) but with
  no flares, no closure and no police car: it's out of reach, and the route's parapets keep cars off it. It's drawn
  only where the route's deck stands MIN_GAP_M or more above the ground the DEM shows under it (the rails' rule,
  `roadside.BRIDGE_GAP_M`); with less, the elevation data predates the bridge and there's no room under it. A road in
  a tunnel of its own, where the route is on plain ground (a motorway tunnel under a city street), is out of sight:
  it's left out without a warning. Past REACH_M it's carried on to VIEW_REACH_M from the crossing while its ground
  keeps clear of everything else's (`_carried`), so its end isn't in plain view from the bridge (22 Dec 2026).
- **A road over the route on its own bridge** (Q8, "yes"): the deck, visual only, in the generic style chosen for the
  route's own bridges (Q3: a concrete beam deck with a concrete barrier and one steel rail), with piers and
  abutments that have colliders where the eye sees them. The deck's top runs straight between the road's heights at
  the bridge way's own ends (as the route's own bridges do, `profile.fill_runs`), and it's drawn only where its
  underside clears the route by CLEARANCE_M or more, the lowest clearance Australian practice allows on local roads
  (5.4 m on main roads). Otherwise the whole structure is left out, with the reason: where the DEM shows no gap
  under the bridge, the elevation data predates it. **A real low bridge** (the maintainer, 18 Nov 2026: "drawn at
  real height for low bridges"): where the route is signed for less than CLEARANCE_M under it (`maxheight`, at least
  `crossings.SIGNED_FLOOR_M`; `crossings.signed_under`), that's the clearance it must keep. Where the deck's top
  stands at least MIN_DEPTH_M above that, the deck keeps its top and is thinner (an old low bridge's deck is shallow);
  else it's raised to a deck MIN_DEPTH_M deep over the route, easing back to the road's own heights by the bridge's
  ends (so the road beyond it meets it), by no more than MAX_RAISE_M. **A bridge signed CLEARANCE_M or more** that the
  road's heights put too low (the maintainer, 18 Nov 2026: "yes", as footbridges and rail bridges are) is raised the
  same way, keeping its full depth, to clear the route by its signed height. Further than MAX_RAISE_M from the
  road's heights, the elevation data likely predates the bridge, and it's left out with that warning, as is a bridge
  the profile stage already finds the data doesn't hold.
- **The road over the route beyond its bridge** (Q9, "yes"): its surface on the terrain for REACH_M past each end of
  the bridge, built as a road under the route's bridge is, with no closure: it's up on its embankment, out of reach.

**The plan** (`plan`, run by the section stage, `03_section/crossing_roads.json`; its format is in docs/ac-format.md)
holds each road to draw as rows a ROW_M apart along its smoothed line, with heights, width and look, and each deck
with its abutments and piers, or why it's left out. The mesh and scenery stages, which run side by side, both read
it: the mesh stage draws from it, and the scenery stage keeps trees, buildings and power-line supports off the roads
and from under the decks.

**The meshes** (`build` and `decks`, run by the mesh stage). A road's ribbon (`mesh.build_ribbon`) gets road, verge
and skirt like a stub's, and joins the terrain's footprint (`mesh.Footprint`). It keeps off the ground the route, its
side roads' stubs and its roundabouts already take, and off the other crossing roads drawn before it (major roads
first): where even its road and verge would reach them, its rows are left out, so a road under the route's bridge
stops short of today's embankment either side of it (the route's own open deck, with the terrain under it, is stage
1's work; where the route's ground leaves room under the deck, the road carries on under it). A deck is its own
visual meshes, `BRIDGE_X<k>_*`, and its colliders, `1WALL_PIER_X<k>` and `1WALL_ABUT_X<k>`. The ground under a deck
is held below its underside (`GroundUnderDecks`), as `water.lowered` holds it under water.

**What a deck's structure keeps off** (19 Nov 2026; before, an abutment could stand on another road, and the build
failed validation, or a slip ramp under the deck was left out): the plan places a deck after the side roads' stubs,
the roundabouts, the slip ramps and the forks' gores, and keeps its piers and abutments off them and off the other
crossing roads (OFF_ROADS_M). A deck's end, from its abutment's face to the bridge's end, is where the ground rises
into it, so it keeps off the roads at the route's level (the stubs, rings, ramps and gores, and the roads under the
route's bridges): its face moves out along the bridge, and a road there passes under its open span. A deck can't
end on one, so if the face would have to reach the bridge's end, it's left out (`no_room`). Its walls keep off the
other bridges' approaches, which run at its own level beside it: its wing walls stop short of the bridge's end.
Its piers keep off the other roads its way passes over too (14 Dec 2026), which the route's build doesn't draw (the
route's other carriageway, a ramp beside it: `roads_under`, from the route stage, `_roads_under`).

**A ramp merging beside a road under the route's bridge** (14 Dec 2026; before, only the major road was drawn, the two
running too close for both): a link road under the bridge that runs within a verge of a road of higher class there,
and whose line runs onto that road's further along, is planned as a slip ramp on it (`_merges`, with `core.ramps`'
plan and meshes): the road widened over the taper as one surface, the gore painted, the nose of mown grass, the ramp's
own ribbon from the nose out to where it would have been drawn alone. The major road is drawn on over the ramp's mouth
with rows a metre apart, its verge and skirt cut across the mouth and its edge line broken over the taper. Where that
can't be built (the major road not drawn whole, as beside an embankment), the ramp is drawn as before: left out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import ai_line
from mapcreator.core import centreline as cl
from mapcreator.core import crossings as crossings_core
from mapcreator.core import dem_age
from mapcreator.core import junctions as jn
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import mesh
from mapcreator.core import profile as pf
from mapcreator.core import section as sec
from mapcreator.core import textures
from mapcreator.core.kerbs import GRASS_MATERIAL, ground_uv
from mapcreator.core.scene import MAX_VERTICES, LocalFrame, Material, Mesh

FORMAT_VERSION = 1

REACH_M = 40.0  # each crossing road is drawn this far past the route's deck (under) or past its bridge's ends (over)
VIEW_REACH_M = 280.0  # a road under the route's bridge is carried on to this far from the crossing where it's clear, so
# it isn't seen ending square in the grass from the bridge (at 130 m it was, in game): within `crossings.ROAD_REACH_M`
DECK_EDGE_M = 1.5  # the route's deck reaches this far past its road's edge: the kerb, footway and parapet (stage 1)
ROW_M = 2.0  # a crossing road's rows, and a deck's, this far apart
DEM_SMOOTH_M = 15.0  # a crossing road's heights: the DEM along it, smoothed over this, as a stub's own profile
FILL_PAD_M = 3.0  # a deck's top runs straight between the road's heights this far past its ends (`profile.fill_runs`)
MIN_GAP_M = 1.5  # a road under the route's bridge needs the deck this far above the DEM's ground under it
CLEARANCE_M = 4.6  # a deck over the route needs its underside this far above the route's road and verges
DECK_DEPTH_M = 1.3  # a beam deck's depth, its road's surface to its underside (a guess at a typical overpass)
KERB_M = 1.0  # a deck's concrete footway either side of its road, as the route's own bridges have (Q5)
PARAPET_W = 0.35  # the concrete barrier's width
PARAPET_H = 0.8  # its height above the footway
RAIL_TOP = 1.1  # the steel rail's top above the footway
RAIL_SIZE = 0.1  # its square section
RAIL_POST_M = 2.5  # its posts this far apart
POST_SIZE = 0.08
ABUT_GAP_M = 2.0  # an abutment's face stands where the ground under the deck rises within this of its underside...
ABUT_CLEAR_M = 1.5  # ...and at least this far beyond the route's verge
ABUT_RAMP_M = 2.0  # behind the face the ground may rise into the deck's end over this
UNDER_CLEAR_M = 0.5  # the ground under a deck's open span is held this far below its underside
TOP_CLEAR_M = 0.3  # and under its ends this far below its top
CLAMP_BEYOND_M = 2.0  # the ground is held down this far beyond the deck's edges too
PIER_SPAN_M = 30.0  # a span longer than this between abutments gets piers
PIER_CLEAR_M = 1.5  # a pier stands at least this far from the route's road edge...
PIER_GRID_CLEAR_M = 3.0  # ...and this far within GRID_ZONE_M of either end of the route, clear of the grid's spawns
GRID_ZONE_M = 100.0
PIER_R = 0.45  # a pier column's radius
PIER_SIDES = 8
HEADSTOCK = (1.0, 0.8)  # the beam across a pier's columns under the deck: along the deck, deep
WALL_EMBED_M = 0.3  # walls and colliders reach this far below the ground
PIER_EMBED_M = 0.5
PIER_COLLIDER = (-1.0, 3.0)  # a pier's collider, from its ground, as a tree trunk's (`scenery.TRUNK_COLLIDER`)
MIN_ROWS = 6  # a piece of crossing road with fewer rows (10 m) isn't drawn
MIN_DEPTH_M = 0.5  # a deck drawn at a signed height under CLEARANCE_M is at least this deep (estimate)
MAX_RAISE_M = 2.0  # nor is it raised more than this over the road's own heights to reach its signed height
MAX_EASE_GRADE = 0.25  # nor made to ease back to them more steeply than this
PIER_OFF_ROADS_M = 0.5  # a pier's columns stand at least this far off a side road's stub or a roundabout's ring
OFF_ROADS_M = 0.25  # and an abutment this far off any other road: off it, as the validator asks, with a margin for
# the built road's few centimetres from its plan (today's abutments stand 0.3 m and more from the roads beside them)
UNDER_ROAD_M = 40.0  # another road under a bridge over the route, which its piers keep off: this far either side of it
MERGE_JOIN_M = 0.5  # a ramp beside a road under the route's bridge joins it where its line comes this near the road's
MERGE_PAD_ROWS = 5  # and that road is drawn on this many metres past the ramp's mouth either end at least...
MERGE_CARRY_M = REACH_M  # ...and on to this far past it (its nose island and its join), or to VIEW_REACH_M from the
# crossing where that's further, where its line runs that far and its ground keeps clear of the others'
MERGE_STUB_MIN_M = 20.0  # the ramp's own ribbon past its nose: at least this, or out to where it was drawn on its own
MERGE_UNDER_DECK_M = 60.0  # within this of the route's bridge, the ramp's stub isn't held off the route's centreline
MERGE_ID_BASE = 300000  # merges' ids, apart from the ramps' (200000 up)
OVER_HALF_M = 10.0  # a road carried on keeps this far off the line of a road over the route, whose bridge comes first
CLEAR_M = 0.5  # between a crossing road's ground and the route's, a stub's, or another crossing road's, as a stub's
MIN_VERGE_M = 0.3  # where only its verge would reach that ground, the verge narrows to this at the least...
VERGE_TAPER = 0.25  # ...by this much a metre either side of there
WINDOW_M = 400.0  # crossing roads' meshes are packed by material per this much of the route, as the stubs' are
FADE_RUN_M = 150.0  # the last metres (`textures.ROAD_FADE_M` at most) of a stretch at least this long fade into the
# ground: its end is well away from the route's bridge
FADE_CLEAR_ROWS = 3  # it starts at least this many rows past a ramp's mouth
FADE_EASE_M = 36.0  # over its last metres, all but clear by then, the road's own ground eases back into the land's
FADE_SINK_M = 0.04  # the ground under the fading strip lies this far below it
FADE_MESH = "ROADFADE_"  # its meshes: visual only
FADE_SUFFIX = "_fade"  # their materials and textures, after the road's own (`textures.road_fade`)
MATCH_M = 50.0  # a crossing is found on the smoothed centreline within this of where its route distance falls
CLASS_RANK = {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4, "unclassified": 5,
              "residential": 6, "living_street": 7, "road": 8}
CONCRETE = "bridge_concrete"  # the deck's concrete: the roundabouts' weathered-concrete texture (`textures.kerb`)
SOFFIT = "bridge_soffit"  # its underside: the same texture, darker, since nothing lights it from below
CONCRETE_TEXTURE = "kerb"
RAIL_MATERIAL = "rail"  # the guard rails' galvanised steel (`roadside`)
PIER_MESH = "1WALL_PIER"  # the piers' and abutments' invisible colliders: solid, as any physics mesh named WALL
ABUTMENT_MESH = "1WALL_ABUT"
DECK_MESH = "BRIDGE_X"  # a deck's visual meshes
KN5_PROPERTIES = {CONCRETE: {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.03, "ksSpecularEXP": 12.0},
                  SOFFIT: {"ksAmbient": 0.22, "ksDiffuse": 0.3, "ksSpecular": 0.01, "ksSpecularEXP": 8.0}}
# Why a crossing isn't drawn, as the build's warnings say it. The elevation data's own reasons are the profile stage's
# verdict (`core.dem_age`), worded as it words them, with what was left out.
DEM_REASONS = {"dem_predates": False, "dem_coarse": True}  # reason: whether it's the coarse one (`dem_age.warning`)
REASONS = {
    "not_a_bridge": "it isn't mapped as a bridge",
    "long_bridge": "its bridge runs on further than the road data is followed",
    "short": "there's too little of it to draw",
    "no_room": "one end of its bridge would stand on a road beside the route there (a slip ramp, a side road or a road "
               "under the route's bridge), with no room for an abutment clear of it",
    "no_elevation": "there's no elevation data along it",
}
IN_TUNNEL = "in_a_tunnel"  # under plain ground, not under a bridge of the route's: nothing to see, so no warning
LEFT_OUT = {"over": "its deck is left out", "under": "the road under it is left out"}


# -- the plan ---------------------------------------------------------------------------------------------------------

def _rank(highway: str | None) -> float:
    h = str(highway or "")
    return CLASS_RANK.get(h.removesuffix("_link"), len(CLASS_RANK)) + (0.5 if h.endswith("_link") else 0.0)


class _Route:
    """The route's smoothed centreline and cross-section, and projections onto its stretch near a crossing."""

    def __init__(self, c, section):
        self.s = np.asarray(c["s"], float)
        self.xy = np.asarray(c["xy"], float)
        self.heading = np.asarray(c["heading"], float)
        self.z = np.asarray(c["z"], float)
        self.z_raw = np.asarray(c["z_raw"], float) if "z_raw" in c else self.z
        self.half = {"L": np.asarray(section["half_left"], float), "R": np.asarray(section["half_right"], float)}
        self.slope = {"L": np.asarray(section["slope_left"], float), "R": np.asarray(section["slope_right"], float)}

    def station(self, crossing: dict, scale: float) -> float:
        near = np.flatnonzero(np.abs(self.s - crossing["at_m"] * scale) <= MATCH_M)
        p = np.asarray(crossing["xy"], float)
        if len(near) < 2:
            return jn._station(self.xy, self.s, p, crossing["at_m"] * scale)
        return jn._station(self.xy[near], self.s[near], p, crossing["at_m"] * scale)

    def project(self, at: float, p: np.ndarray, reach: float = 300.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each point's station, offset (+ to the left) and whether it lies alongside the route's stretch within
        `reach` of station `at` (not past its ends)."""
        idx = np.flatnonzero(np.abs(self.s - at) <= reach)
        p = np.atleast_2d(np.asarray(p, float))
        _, k = cKDTree(self.xy[idx]).query(p)
        i = idx[k]
        h = self.heading[i]
        d = p - self.xy[i]
        st = self.s[i] + d[:, 0] * np.cos(h) + d[:, 1] * np.sin(h)
        off = -d[:, 0] * np.sin(h) + d[:, 1] * np.cos(h)
        inside = (st >= self.s[0]) & (st <= self.s[-1])
        return st, off, inside

    def half_at(self, st: np.ndarray, off: np.ndarray) -> np.ndarray:
        return np.where(off >= 0, np.interp(st, self.s, self.half["L"]), np.interp(st, self.s, self.half["R"]))

    def surface(self, st: np.ndarray, off: np.ndarray) -> np.ndarray:
        """The route's road surface, carried on over its verge as the verge falls, at (station, offset)."""
        half = self.half_at(st, off)
        slope = np.where(off >= 0, np.interp(st, self.s, self.slope["L"]), np.interp(st, self.s, self.slope["R"]))
        a = np.abs(off)
        return (np.interp(st, self.s, self.z) - slope * np.minimum(a, half)
                - mesh.VERGE_FALL * np.clip(a - half, 0.0, None))


def _road_line(crossing: dict) -> dict | None:
    """The crossing road's line through the ways that carry it on (`crossings.road_through`), or, from a route stage
    before those were followed, the crossing way's own: None without either."""
    road = crossing.get("road")
    if road:
        return road
    if not crossing.get("line"):
        return None
    line = np.asarray(crossing["line"], float)
    return {"line": crossing["line"], "at_m": crossing.get("line_at_m", 0.0),
            "ways": [{"way_id": crossing.get("way_id"), "from_m": 0.0, "to_m": float(cl.cumulative(line)[-1]),
                      "bridge": bool(crossing.get("bridge")), "tunnel": bool(crossing.get("tunnel")),
                      "level": crossing.get("level"), "highway": crossing.get("highway")}], "ends": ["length", "length"]}


@dataclass
class _Line:
    """A crossing road's smoothed line, a station every metre, with its own crossing's station on it."""

    s: np.ndarray
    xy: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    at: float
    raw: np.ndarray
    raw_at: float

    def to_s(self, raw_m: float) -> float:
        """Where a point `raw_m` along the mapped line falls on the smoothed one."""
        rs = cl.cumulative(self.raw)
        p = np.array([np.interp(raw_m, rs, self.raw[:, 0]), np.interp(raw_m, rs, self.raw[:, 1])])
        return jn._station(self.xy, self.s, p, raw_m - self.raw_at + self.at)

    def rows(self, a: float, b: float) -> np.ndarray:
        """Stations from a to b, ROW_M apart, both ends exact."""
        n = max(int(math.ceil((b - a) / ROW_M - 1e-6)), 1)
        return np.linspace(a, b, n + 1)

    def at_s(self, ss: np.ndarray):
        ss = np.asarray(ss, float)
        xy = np.column_stack([np.interp(ss, self.s, self.xy[:, 0]), np.interp(ss, self.s, self.xy[:, 1])])
        return xy, np.interp(ss, self.s, self.heading), np.interp(ss, self.s, self.curvature)


def _smoothed(road: dict | None) -> _Line | None:
    if road is None:
        return None
    raw = np.asarray(road["line"], float)
    if len(raw) < 2:
        return None
    keep = np.concatenate([[True], np.hypot(*np.diff(raw, axis=0).T) > 1e-6])
    raw = raw[keep]
    try:
        sm = cl.smooth(raw)
    except ValueError:
        return None
    rs = cl.cumulative(raw)
    at_raw = float(road["at_m"])
    p = np.array([np.interp(at_raw, rs, raw[:, 0]), np.interp(at_raw, rs, raw[:, 1])])
    at = jn._station(sm.xy, sm.s, p, at_raw)
    return _Line(sm.s, sm.xy, sm.heading, sm.curvature, at, raw, at_raw)


def _heights(line: _Line, dem_sample, mask: np.ndarray | None = None, humps_at: float | None = None,
             road: dict | None = None):
    """The road's surface along `line`'s stations: the DEM smoothed over DEM_SMOOTH_M, with the stations in `mask` (a
    bridge) run straight between the road's heights FILL_PAD_M past their ends, and with `humps_at` (where it
    passes under the route) a hump the DEM shows there bridged, as on the route (`profile.humps_under`). With
    `road` (the crossing's or road's record, for its class and posted limit), ground no road could follow is rebuilt,
    as on the route (`profile.mend`). Returns the heights and the raw DEM, or None with no elevation at all."""
    raw = dem_sample(line.xy[:, 0], line.xy[:, 1])
    ok = np.isfinite(raw)
    if ok.sum() < 2:
        return None
    raw = np.interp(line.s, line.s[ok], raw[ok])
    fill = np.zeros(len(line.s), bool) if mask is None else mask.copy()
    if humps_at is not None:
        fill |= pf.humps_under(line.s, raw, [humps_at])
    try:
        z, _ = pf.fill_runs(line.s, raw, fill, pad_m=FILL_PAD_M if fill.any() else 0.0)
    except pf.NoElevation:
        return None
    smooth = uniform_filter1d(z, max(int(round(DEM_SMOOTH_M)), 1), mode="nearest")
    return smooth if road is None else _mended(line, z, smooth, fill, road), raw


def _mended(line: _Line, z: np.ndarray, smooth: np.ndarray, fill: np.ndarray, road: dict) -> np.ndarray:
    """The road's heights (`smooth`) with the places no road could follow taken from the profile `profile.mend` makes
    of `z`, judged and smoothed as the route's is, eased in over DEM_SMOOTH_M."""
    if len(line.s) < 50:
        return smooth
    tags = {**(road.get("tags") or {}), **{k: road[k] for k in ("highway", "maxspeed") if road.get(k)}}
    prof = pf.smooth_profile(line.s, z, fill)
    fit = pf.mend_speed(tags.get("highway"), kerbs_core.maxspeed_kmh(tags))
    speed = ai_line.speed_profile(line.s, line.curvature, prof.grade, fit)
    mended, moved = pf.mend(line.s, prof, z, speed, np.ones(len(line.s), bool),
                            pf.mend_limit(tags.get("highway")))
    size = max(int(round(DEM_SMOOTH_M)), 1)
    share = uniform_filter1d((np.abs(moved) > 0.02).astype(float), size, mode="nearest")
    return smooth + share * (mended.z - smooth)


def _look(crossing: dict, width_factor: float) -> dict:
    """Width, surface and look by the route's rules (`core.section`), from the crossing way's tags."""
    tags = {**(crossing.get("tags") or {}), "highway": crossing.get("highway")}
    surface = sec.surface_class(tags) or sec.SEALED
    unsealed = sec.loose(surface)
    mapped, source = sec.width_from_tags(tags, unsealed=unsealed)
    style = sec.style_for(surface, sec.single_lane(tags, mapped, unsealed))
    return {"surface": surface, "style": sec.STYLES[style], "width_m": round(mapped * width_factor, 3),
            "width_mapped_m": round(mapped, 2), "width_source": source,
            "crown": sec.CROWN_UNSEALED if unsealed else sec.CROWN}


def _r2(a):
    return np.round(np.asarray(a, float), 2).tolist()


def _r3(a):
    return np.round(np.asarray(a, float), 3).tolist()


def _rows_record(line: _Line, ss: np.ndarray, z_s: np.ndarray) -> dict:
    xy, h, k = line.at_s(ss)
    return {"s": _r2(ss), "xy": _r2(xy), "z": _r3(np.interp(ss, line.s, z_s)), "heading": np.round(h, 5).tolist(),
            "curvature": np.round(k, 5).tolist()}


def _paved(rows: dict, half: float) -> shapely.Geometry:
    xy = np.asarray(rows["xy"], float)
    if len(xy) < 2:
        return shapely.Polygon()
    return shapely.LineString(xy).buffer(half, cap_style="flat")


def _skip(crossing: dict, at: float, reason: str, **extra) -> dict:
    return {"crossing": crossing.get("id"), "way_id": crossing.get("way_id"), "name": crossing.get("name"),
            "highway": crossing.get("highway"), "relation": crossing["relation"], "station_m": round(at, 1),
            "label": dem_age.label(crossing, at), "reason": reason,
            **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in extra.items()}}


def _verdict(crossing: dict, verdicts: dict | None) -> tuple[str | None, dict]:
    """The profile stage's verdict on the bridge at this crossing (`core.dem_age`): the reason to leave it out
    (`dem_predates` or `dem_coarse`) and what to record with it; None where the elevation data holds the bridge; and
    "measure" where there's no verdict (a profile stage from before them, or a bridge it couldn't judge), so it's
    measured here instead."""
    bridge = (verdicts or {}).get(crossing.get("id"))
    if bridge is None or bridge.get("verdict") not in ("holds", "predates", "coarse"):
        return "measure", {}
    if bridge["verdict"] == "holds":
        return None, {}
    b = dem_age.Bridge(**bridge)
    return ("dem_coarse" if b.verdict == "coarse" else "dem_predates"), {"dem_age": True, "dem_detail": b.detail(),
                                                                          "label": b.label}


def _under(crossing: dict, route: _Route, at: float, dem_sample, width_factor: float, rid: int,
           verdicts: dict | None = None):
    """A road under the route's bridge, or why it isn't drawn."""
    if crossing.get("tunnel") and not (crossing.get("route") or {}).get("bridge"):
        return None, _skip(crossing, at, IN_TUNNEL)
    look = _look(crossing, width_factor)
    w = look["width_m"] / 2
    angle = max(math.radians(max(crossing.get("angle_deg") or 90.0, 10.0)), 1e-3)
    across = w / math.sin(angle) + 1.0
    near = np.abs(route.s - at) <= across
    gap = float(np.max(route.z[near] - route.z_raw[near])) if near.any() else 0.0
    reason, why = _verdict(crossing, verdicts)
    if reason == "measure":  # no verdict: the deck must stand clear of the DEM's ground under it
        reason = "dem_predates" if gap < MIN_GAP_M else None
    if reason is not None:
        return None, _skip(crossing, at, reason, gap_m=gap, **why)
    line = _smoothed(_road_line(crossing))
    if line is None:
        return None, _skip(crossing, at, "short")
    st, off, inside = route.project(at, line.xy)
    band = inside & (np.abs(off) <= route.half_at(st, off) + DECK_EDGE_M) & (np.abs(st - at) <= 50.0)
    k0 = int(np.argmin(np.abs(line.s - line.at)))
    if not band.any():
        i0 = i1 = k0
    else:
        if not band[k0]:
            k0 = int(np.flatnonzero(band)[np.argmin(np.abs(np.flatnonzero(band) - k0))])
        i0, i1 = k0, k0
        while i0 > 0 and band[i0 - 1]:
            i0 -= 1
        while i1 < len(band) - 1 and band[i1 + 1]:
            i1 += 1
    a, b = max(float(line.s[i0]) - REACH_M, 0.0), min(float(line.s[i1]) + REACH_M, float(line.s[-1]))
    hz = _heights(line, dem_sample, humps_at=line.at, road=crossing)
    if hz is None:
        return None, _skip(crossing, at, "no_elevation")
    z_s, _ = hz
    ss = line.rows(a, b)
    if len(ss) < MIN_ROWS:
        return None, _skip(crossing, at, "short")
    rows = _rows_record(line, ss, z_s)
    record = {"id": rid, "kind": "under", "crossings": [crossing.get("id")], "deck": None, "station_m": round(at, 2),
              "label": dem_age.label(crossing, at),
              "way_id": crossing.get("way_id"), "way_ids": [w_["way_id"] for w_ in _road_line(crossing)["ways"]],
              "name": crossing.get("name"), "highway": crossing.get("highway"), "rank": _rank(crossing.get("highway")),
              **look, "gap_m": round(gap, 2), "length_m": round(float(b - a), 1), "rows": rows,
              "outline": _r2(np.asarray(_paved(rows, w).exterior.coords)[:-1])}
    return record, None


def _bridge_span(road: dict, crossing: dict) -> tuple[float, float] | None:
    """The contiguous run of bridge ways along the road's line that holds the crossing, as (from, to) metres along
    the mapped line."""
    ways = road["ways"]
    at = float(road["at_m"])
    hold = [k for k, w in enumerate(ways) if w["from_m"] - 1e-6 <= at <= w["to_m"] + 1e-6 and w["bridge"]]
    if not hold:
        return None
    a = b = hold[0]
    while a > 0 and ways[a - 1]["bridge"] and abs(ways[a - 1]["to_m"] - ways[a]["from_m"]) < 0.05:
        a -= 1
    while b < len(ways) - 1 and ways[b + 1]["bridge"] and abs(ways[b + 1]["from_m"] - ways[b]["to_m"]) < 0.05:
        b += 1
    return float(ways[a]["from_m"]), float(ways[b]["to_m"])


def _deck_points(xy: np.ndarray, heading: np.ndarray, half: float, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Points across each of a deck's rows, `half` either side of its centreline, `step` apart: (rows, across, 2), and
    the offsets."""
    offs = np.linspace(-half, half, max(int(round(2 * half / step)), 1) + 1)
    nrm = cl.normals(heading)
    return xy[:, None, :] + offs[None, :, None] * nrm[:, None, :], offs


def _over(group: list[dict], route: _Route, ats: list[float], dem_sample, width_factor: float, did: int, rid: int,
          verdicts: dict | None = None, keep_off: shapely.Geometry | None = None,
          beside: shapely.Geometry | None = None, level: shapely.Geometry | None = None):
    """A road's bridge over the route, and its approaches, or why it isn't drawn. `keep_off`: the ground no pier's
    column stands on; `beside`: the roads at the route's level, which no deck's end stands on; `level`: the other
    bridges' approaches, which its abutments' walls keep off (each grown by its clearance, `plan`)."""
    crossing = group[0]
    at = ats[0]
    ids = [c.get("id") for c in group]
    if not crossing.get("bridge"):
        return None, [], _skip(crossing, at, "not_a_bridge", crossings=ids)
    flagged = [_verdict(c, verdicts) for c in group]
    reason, why = next(((r, w) for r, w in flagged if r not in (None, "measure")), (None, {}))
    if reason is not None:  # the elevation data doesn't hold it (`core.dem_age`): not measured again
        return None, [], _skip(crossing, at, reason, crossings=ids, **why)
    road = _road_line(crossing)
    span = _bridge_span(road, crossing) if road is not None else None
    line = _smoothed(road)
    if span is None or line is None:
        return None, [], _skip(crossing, at, "short")
    raw_len = float(cl.cumulative(np.asarray(road["line"], float))[-1])
    # A bridge running on CLIP_M or more either side of the crossing is long, as when the road was followed no further.
    clip = crossings_core.CLIP_M
    lo_m, hi_m = max(float(road["at_m"]) - clip, 0.0), min(float(road["at_m"]) + clip, raw_len)
    if span[0] <= lo_m + 0.5 or span[1] >= hi_m - 0.5:
        return None, [], _skip(crossing, at, "long_bridge")
    b0, b1 = sorted((line.to_s(span[0]), line.to_s(span[1])))
    if b1 - b0 < 2 * ROW_M:
        return None, [], _skip(crossing, at, "short")
    on_bridge = (line.s >= b0) & (line.s <= b1)
    hz = _heights(line, dem_sample, mask=on_bridge)
    if hz is None:
        return None, [], _skip(crossing, at, "no_elevation")
    z_s, raw = hz
    dem_gap = float(np.max((z_s - raw)[on_bridge])) if on_bridge.any() else 0.0
    look = _look(crossing, width_factor)
    w = look["width_m"] / 2
    half = w + KERB_M + PARAPET_W
    ss = line.rows(b0, b1)
    xy, hd, _ = line.at_s(ss)
    top = np.interp(ss, line.s, z_s)
    under = top - DECK_DEPTH_M
    # The clearance: the deck's underside over the route's road and verges, sampled every half metre.
    pts, _ = _deck_points(xy, hd, half)
    row_of = np.repeat(np.arange(pts.shape[0]), pts.shape[1])
    on_rows, on_surf = [], []
    for a in ats:
        st, off, inside = route.project(a, pts.reshape(-1, 2))
        on = inside & (np.abs(off) <= route.half_at(st, off) + mesh.VERGE_M) & (np.abs(st - a) <= 150.0)
        if on.any():
            on_rows.append(row_of[on])
            on_surf.append(route.surface(st[on], off[on]))
    if not on_rows:
        return None, [], _skip(crossing, at, "short")
    on_rows, on_surf = np.concatenate(on_rows), np.concatenate(on_surf)
    clearance = float((under[on_rows] - on_surf).min())
    # The clearance the route is signed for under it (at least the floor): a real low bridge under CLEARANCE_M must
    # clear that instead; one signed CLEARANCE_M or more that the road's heights put too low is drawn at its sign.
    signs = [crossings_core.signed_under(c) for c in group]
    signed, signed_on = min(((v, w) for v, w in signs if v is not None), default=(None, None))
    usable = signed is not None and signed >= crossings_core.SIGNED_FLOOR_M
    low = usable and signed < CLEARANCE_M
    needed = signed if low else CLEARANCE_M
    depth, signed_rec = DECK_DEPTH_M, {}
    if signed is not None:
        signed_rec = {"signed_m": signed, "signed_on": signed_on}
    if usable and clearance < min(signed, CLEARANCE_M):
        above = float((top[on_rows] - on_surf).min())  # the deck's top over the route, where it's lowest
        raised = 0.0
        if low and above - signed >= MIN_DEPTH_M:
            depth = min(above - signed, DECK_DEPTH_M)  # a low bridge keeps its top, its deck thinner
        else:
            # Raised to its sign: a low bridge's deck MIN_DEPTH_M deep, a full-height one's its full depth.
            depth = MIN_DEPTH_M if low else DECK_DEPTH_M
            raised = signed + depth - above
            r0, r1 = int(on_rows.min()), int(on_rows.max())
            run_a, run_b = float(ss[r0] - ss[0]), float(ss[-1] - ss[r1])
            if raised > MAX_RAISE_M or raised > MAX_EASE_GRADE * max(min(run_a, run_b), 1e-6):
                return None, [], _skip(crossing, at, "dem_predates", crossings=ids, clearance_m=clearance,
                                       dem_gap_m=dem_gap, **signed_rec)
            # Level over the route, easing back to the road's own heights by the bridge's ends.
            ease = np.ones(len(ss))
            ease[:r0] = (ss[:r0] - ss[0]) / max(run_a, 1e-9)
            ease[r1 + 1:] = (ss[-1] - ss[r1 + 1:]) / max(run_b, 1e-9)
            top = top + raised * ease
        under = top - depth
        clearance = float((under[on_rows] - on_surf).min())
        signed_rec |= {"height_from": "signed", "raised_m": round(raised, 2)}
    if clearance < needed - 0.005:
        # With no verdict on it, a DEM that shows no gap under the bridge predates it.
        measured = all(r == "measure" for r, _ in flagged)
        reason = "dem_predates" if measured and dem_gap < MIN_GAP_M and signed is None else "low_clearance"
        return None, [], _skip(crossing, at, reason, crossings=ids, clearance_m=clearance, dem_gap_m=dem_gap,
                               **signed_rec)
    # The abutments: from the route outwards, where the ground under the deck rises to near its underside, clear of
    # the route's verge: of each pass, where it goes under the bridge more than once (out on one carriageway of a
    # divided road and back on the other).
    ground = np.interp(ss, line.s, raw)
    passes = []
    for a in ats:
        st, off, inside = (v.reshape(pts.shape[:2]) for v in route.project(a, pts.reshape(-1, 2)))
        one_side = (off > 0).all(axis=1) | (off < 0).all(axis=1) | ~inside.any(axis=1)
        passes.append((st, np.abs(off) - route.half_at(st, off), inside, one_side))
    clear_row = np.all([(~inside | (edge - mesh.VERGE_M >= ABUT_CLEAR_M)).all(axis=1) & one_side
                        for _, edge, inside, one_side in passes], axis=0)
    k_ats = [int(np.argmin(np.hypot(*(xy - np.asarray(c["xy"], float)).T))) for c in group]
    faces = []
    for direction, end, k_at in ((-1, 0, min(k_ats)), (1, len(ss) - 1, max(k_ats))):
        face = end
        k = k_at
        while 0 <= k + direction < len(ss) and k != end:
            k += direction
            if clear_row[k] and ground[k] >= under[k] - ABUT_GAP_M:
                face = k
                break
        faces.append(face)
    fa, fb = faces
    if fb - fa < 2:
        fa, fb = 0, len(ss) - 1
    # Each abutment clear of the other roads: its face moved out along the bridge, its wing walls cut short.
    abutments = []
    for end, face, last in (("start", fa, 0), ("end", fb, len(ss) - 1)):
        fit = _abutment(xy, hd, half, face, last, beside, level)
        if fit is None:
            return None, [], _skip(crossing, at, "no_room", crossings=ids)
        abutments.append({"end": end, "face_row": fit[0], "end_row": fit[1]})
    fa, fb = abutments[0]["face_row"], abutments[1]["face_row"]
    # Piers: over PIER_SPAN_M between the faces, evenly, each moved along to clear the route's road on every pass.
    piers = []
    span_m = float(ss[fb] - ss[fa])
    if span_m > PIER_SPAN_M:
        n = int(math.ceil(span_m / PIER_SPAN_M))
        ok_row = np.ones(len(ss), bool)
        for st, edge, inside, one_side in passes:
            limit = np.where((st < route.s[0] + GRID_ZONE_M) | (st > route.s[-1] - GRID_ZONE_M), PIER_GRID_CLEAR_M,
                             PIER_CLEAR_M)
            ok_row &= (~inside | (edge >= limit + PIER_R)).all(axis=1) & one_side
        reach = max(int(round(span_m / n / 2 / ROW_M)), 1)
        offs = np.linspace(-(half - 1.2), half - 1.2, 2 if 2 * half < 10.0 else 3)

        def columns(kk):
            return xy[kk] + offs[:, None] * cl.normals(np.array([hd[kk]]))[0][None, :]

        def off_roads(kk):  # not on a side road's stub or a roundabout's ring
            return keep_off is None or not shapely.intersects_xy(keep_off, *columns(kk).T).any()

        for i in range(1, n):
            want = fa + (fb - fa) * i / n
            cands = [k for k in range(int(want) - reach, int(math.ceil(want)) + reach + 1)
                     if fa + 2 <= k <= fb - 2 and ok_row[k] and off_roads(k)]
            if not cands:
                continue
            k = min(cands, key=lambda kk: abs(kk - want))
            if any(abs(k - p["row"]) < 2 for p in piers):
                continue
            piers.append({"row": k, "xy": _r2(xy[k]), "columns": _r2(columns(k))})
    deck_rows = {"s": _r2(ss), "xy": _r2(xy), "z": _r3(top), "heading": np.round(hd, 5).tolist()}
    outline = _r2(np.asarray(shapely.LineString(xy).buffer(half, cap_style="flat").exterior.coords)[:-1])
    deck = {"id": did, "crossings": ids, "station_m": round(at, 2), "label": dem_age.label(crossing, at),
            "way_id": crossing.get("way_id"),
            "name": crossing.get("name"), "highway": crossing.get("highway"), **look,
            "deck_half_m": round(half, 3), "depth_m": round(depth, 3), "clearance_m": round(clearance, 2),
            "required_clearance_m": needed, **signed_rec,
            "dem_gap_m": round(dem_gap, 2), "length_m": round(float(b1 - b0), 1), "rows": deck_rows,
            "abutments": abutments,
            "piers": piers, "approaches": [], "outline": outline}
    approaches = []
    for a, b in ((max(b0 - REACH_M, 0.0), b0), (b1, min(b1 + REACH_M, float(line.s[-1])))):
        if b - a < (MIN_ROWS - 1) * ROW_M - 1e-6:
            continue
        rss = line.rows(a, b)
        rows = _rows_record(line, rss, z_s)
        approaches.append({
            "id": rid + len(approaches), "kind": "approach", "crossings": [c.get("id") for c in group], "deck": did,
            "station_m": round(at, 2), "label": dem_age.label(crossing, at), "way_id": crossing.get("way_id"),
            "way_ids": [w_["way_id"] for w_ in road["ways"]], "name": crossing.get("name"),
            "highway": crossing.get("highway"), "rank": _rank(crossing.get("highway")), **look,
            "length_m": round(float(b - a), 1), "rows": rows,
            "outline": _r2(np.asarray(_paved(rows, w).exterior.coords)[:-1])})
    deck["approaches"] = [r["id"] for r in approaches]
    return deck, approaches, None


def _end(xy: np.ndarray, hd: np.ndarray, half: float, a: int, b: int) -> shapely.Geometry:
    """A deck's plan from row `a` to row `b`; at one row, its end across."""
    lo, hi = sorted((a, b))
    if hi > lo:
        return shapely.LineString(xy[lo:hi + 1]).buffer(half, cap_style="flat")
    n = cl.normals(np.array([hd[lo]]))[0]
    return shapely.LineString([xy[lo] - n * half, xy[lo] + n * half]).buffer(ROW_M / 2, cap_style="flat")


def _abutment(xy: np.ndarray, hd: np.ndarray, half: float, face: int, last: int, beside: shapely.Geometry | None,
              level: shapely.Geometry | None) -> tuple[int, int] | None:
    """Where an abutment fits, as (face row, end row), its face first at `face` and its wing walls running to the
    bridge's end (`last`). The deck's end, from its face to the bridge's end, keeps off `beside`: the face moves out
    along the bridge, but not to its end unless it was there already (a deck can't end on a road at the route's
    level), so None if it can't. The face and wing walls keep off `level`: the wings stop short of the bridge's end,
    the face moving out only where even the shortest won't fit (at the bridge's end there are no walls)."""
    out = 1 if last > face else -1
    for f in range(face, last + out, out) if face != last else [last]:
        if beside is not None and (f != last or face != last) and beside.intersects(_end(xy, hd, half, f, last)):
            continue
        if f == last:
            return f, last
        for g in range(last, f, -out):
            if level is None or not level.intersects(_end(xy, hd, half, f, g)):
                return f, g
    return None


def plan(crossings: list[dict], c, section, dem_sample, *, width_factor: float = 1.0,
         route_length_m: float | None = None, dem_ages: dict | None = None,
         keep_off: list[np.ndarray] | None = None) -> dict:
    """The roads crossing the route to draw, the decks over it, and those left out: the content of
    crossing_roads.json. `crossings` are crossings.json's; `c` and `section` the smoothed centreline's and
    cross-section's arrays; `route_length_m` the routed polyline's length, to find each crossing on the smoothed
    centreline (its stations drift from the routed line's). `dem_ages`: the profile stage's verdicts on the bridges
    (`core.dem_age`, `02_profile/dem_age.json`). A bridge the elevation data doesn't hold is left out on its word;
    without a verdict the plan measures the DEM itself. `keep_off`: the paved outlines (n, 2) of the roads at the
    route's level beside it, planned before the crossing roads: the side roads' stubs, the roundabouts' rings, and the
    slip ramps and the forks' gores with their nose islands. No pier stands on them (PIER_OFF_ROADS_M and its radius
    clear), nor any deck's end (OFF_ROADS_M clear); nor on the roads under the route's bridges, planned here first.
    The piers and the abutments' walls keep off the other bridges' approaches too (`_abutment`)."""
    route = _Route(c, section)
    verdicts = {i: b for b in (dem_ages or {}).get("bridges") or [] for i in b.get("crossings") or []}
    scale = float(route.s[-1]) / route_length_m if route_length_m else 1.0
    under, under_skipped = [], []
    groups: dict[int, list[tuple[dict, float]]] = {}
    for cr in crossings:
        at = route.station(cr, scale)
        if cr.get("relation") == "under":
            road, skip = _under(cr, route, at, dem_sample, width_factor, len(under), verdicts)
            (under.append(road) if road is not None else under_skipped.append(skip))
        elif cr.get("relation") == "over" and not (cr.get("route") or {}).get("tunnel"):
            groups.setdefault(cr.get("way_id"), []).append((cr, at))
    # A ramp running beside a major road under the route's bridge, merging into it or leaving it: the two drawn as one
    # surface with the ramp's gore (`_merges`), where they would otherwise keep only the major one (`build`).
    beside = [np.asarray(o, float) for o in keep_off or [] if len(o) >= 3]
    by_id = {cr.get("id"): cr for cr in crossings}
    # What a road under the route's bridge isn't carried on into: the roads at the route's level, and those over it.
    held = beside + [np.asarray(shapely.LineString(ln["line"]).buffer(OVER_HALF_M).exterior.coords)[:-1]
                     for ln in (_road_line(cr) for cr in crossings if cr.get("relation") == "over")
                     if ln is not None and len(ln["line"]) > 1]
    merges, under = _merges(under, by_id, route, dem_sample, width_factor, held)
    under = _carry_on(under, merges, by_id, route, dem_sample, held)
    beside += [np.asarray(r["outline"], float) for r in under]
    beside += [np.asarray(m["outline"], float) for m in merges]
    at_level = _grown(beside, OFF_ROADS_M)
    # The decks planned once without the other bridges' approaches, then again keeping off those of the decks drawn,
    # until the decks drawn are the same (an approach's place doesn't depend on its deck's abutments). A deck keeps
    # off the approaches of the roads the mesh stage draws before or with its own (major roads first); those drawn
    # after keep off its piers and abutments there (`build`).
    drawn: dict = {}
    for _ in range(len(groups) + 1):  # bounded, should two decks' approaches keep each other out by turns
        roads, decks, skipped = list(under), [], list(under_skipped)
        for key, group in groups.items():
            rank = _rank(group[0][0].get("highway"))
            others = [o for k, (r, outlines) in drawn.items() if k != key and r <= rank for o in outlines]
            hidden = [o for g in group for o in _roads_under(g[0], width_factor)]
            deck, approaches, skip = _over([g[0] for g in group], route, [g[1] for g in group], dem_sample,
                                           width_factor, len(decks), len(roads), verdicts,
                                           keep_off=_grown(beside + others + hidden, PIER_R + PIER_OFF_ROADS_M),
                                           beside=at_level, level=_grown(others, OFF_ROADS_M))
            if deck is None:
                skipped.append(skip)
                continue
            decks.append(deck)
            roads += approaches
        now = {d["way_id"]: (_rank(d["highway"]), [np.asarray(r["outline"], float) for r in roads
                                                  if r.get("deck") == d["id"]]) for d in decks}
        if now.keys() == drawn.keys():
            break
        drawn = now
    return {"version": FORMAT_VERSION,
            "rule": {"reach_m": REACH_M, "view_reach_m": VIEW_REACH_M, "deck_edge_m": DECK_EDGE_M,
                     "row_m": ROW_M, "min_gap_m": MIN_GAP_M,
                     "clearance_m": CLEARANCE_M, "deck_depth_m": DECK_DEPTH_M, "kerb_m": KERB_M,
                     "parapet_m": [PARAPET_W, PARAPET_H], "rail_top_m": RAIL_TOP, "pier_span_m": PIER_SPAN_M,
                     "pier_clear_m": PIER_CLEAR_M, "abutment_gap_m": ABUT_GAP_M, "width_factor": width_factor},
            "roads": roads, "decks": decks, "merges": merges,
            "skipped": sorted(skipped, key=lambda k: (k["station_m"], k["crossing"]))}


def _roads_under(crossing: dict, width_factor: float = 1.0) -> list[np.ndarray]:
    """The other roads under a bridge over the route (`roads_under`, from the route stage: the route's other
    carriageway, a ramp beside it), which aren't drawn on the route's build: each a straight piece UNDER_ROAD_M either
    side of where the bridge's way crosses it, its paved half width and PIER_CLEAR_M either side (less what `plan`
    grows the piers' keep-off ground by), as the route's own road keeps a pier PIER_CLEAR_M off its edge."""
    out = []
    for r in crossing.get("roads_under") or []:
        if r.get("xy") is None or r.get("dir") is None:
            continue
        p, d = np.asarray(r["xy"], float), np.asarray(r["dir"], float)
        half = sec.width_from_tags(r.get("tags") or {})[0] * width_factor / 2
        geom = shapely.LineString([p - d * UNDER_ROAD_M, p + d * UNDER_ROAD_M]).buffer(
            half + PIER_CLEAR_M - PIER_OFF_ROADS_M, cap_style="flat")
        out.append(np.asarray(geom.exterior.coords)[:-1])
    return out


# -- ramps merging beside a road under the route's bridge ---------------------------------------------------------------

def _join(link: np.ndarray, link_at: float, main: np.ndarray) -> tuple[float, int] | None:
    """Where a ramp's line (`link`, its crossing `link_at` metres along it) first runs onto the major road's (`main`)
    looking outwards from the crossing: (metres along the ramp's line, direction it was found in, +1 or -1), the nearer
    of the two; None if it never does within its line."""
    s = cl.cumulative(link)
    near = shapely.distance(shapely.LineString(main), shapely.points(link)) <= MERGE_JOIN_M
    best = None
    for d in (1, -1):
        idx = np.flatnonzero(near & ((s - link_at) * d > 0))
        if not len(idx):
            continue
        i = int(idx[0] if d > 0 else idx[-1])
        if best is None or abs(s[i] - link_at) < abs(best[0] - link_at):
            best = (float(s[i]), d)
    return best


def _main_arrays(line: _Line, z: np.ndarray, look: dict, i0: int, i1: int) -> tuple[dict, dict]:
    """The major road's rows i0 to i1 as `stubs._Mainline` takes a route's centreline and cross-section: a station
    every metre, its crown both sides."""
    sl = slice(i0, i1 + 1)
    n = i1 - i0 + 1
    w = look["width_m"] / 2
    c = {"s": line.s[sl], "xy": line.xy[sl], "heading": line.heading[sl], "z": z[sl], "curvature": line.curvature[sl]}
    section = {"half_left": np.full(n, w), "half_right": np.full(n, w), "slope_left": np.full(n, look["crown"]),
               "slope_right": np.full(n, look["crown"]),
               "style": np.full(n, sec.STYLES.index(look["style"]), np.int8)}
    return c, section


def _ramp_kind(link: dict, toward_join: int) -> str:
    """How traffic uses a ramp beside a road, as `ramps.find` says it: `merge` where a one-way ramp runs into the
    join, `diverge` where it runs out of it, else `two_way`. The crossing road's line runs its way's way (`road_through`
    follows on from the way's own nodes), so a one-way ramp runs along it, or against it on `oneway=-1`."""
    oneway = str((link.get("tags") or {}).get("oneway", "")).lower()
    if oneway in ("yes", "true", "1"):
        return "merge" if toward_join > 0 else "diverge"
    if oneway == "-1":
        return "diverge" if toward_join > 0 else "merge"
    return "two_way"


def _merge(link_rec: dict, main_rec: dict, link: dict, main: dict, route: _Route, dem_sample, width_factor: float,
           mid: int, blocking: shapely.Geometry | None = None,
           roads: shapely.Geometry | None = None) -> tuple[dict, dict] | None:
    """A ramp (`link_rec`, under the route's bridge, crossing `link`) running beside a major road under it
    (`main_rec`, crossing `main`) that it merges into or leaves, planned as a slip ramp on that road (`core.ramps`): the
    road widened over the taper, the gore painted, its nose of mown grass and the ramp's own ribbon from there out to
    where the ramp would have been drawn. Returns the merge's record and the major road's record carried on over the
    whole mouth and past it (`blocking` and `roads`: the ground it stops short of, `_carry_clear`), with rows a metre
    apart, or None where it can't be drawn that way."""
    from mapcreator.core import ramps as ramps_core
    from mapcreator.core import stubs

    road_l, road_m = _road_line(link), _road_line(main)
    if road_l is None or road_m is None:
        return None
    raw_l = np.asarray(road_l["line"], float)
    found = _join(raw_l, float(road_l["at_m"]), np.asarray(road_m["line"], float))
    line = _smoothed(road_m)
    if found is None or line is None:
        return None
    j_at, toward = found
    rs = cl.cumulative(raw_l)
    j_xy = np.array([np.interp(j_at, rs, raw_l[:, 0]), np.interp(j_at, rs, raw_l[:, 1])])
    # The ramp's line from the join outwards, past its crossing, to the end of its line.
    out = raw_l[rs < j_at][::-1] if toward > 0 else raw_l[rs > j_at]
    ramp_line = np.vstack([j_xy[None], out])
    d_line = cl.cumulative(ramp_line)
    hz = _heights(line, dem_sample, humps_at=line.at, road=main)
    if hz is None or d_line[-1] < 3 * ramps_core.MIN_RIBBON_M:
        return None
    z_s, _ = hz
    look = _look(main, width_factor)
    at = jn._station(line.xy, line.s, j_xy, float(shapely.LineString(np.asarray(road_m["line"], float)).project(
        shapely.Point(j_xy))) - float(road_m["at_m"]) + line.at)
    # Which side of the road the ramp runs on: its crossing's, square to the road there.
    k = int(np.argmin(np.hypot(*(line.xy - np.asarray(link["xy"], float)).T)))
    rel = np.asarray(link["xy"], float) - line.xy[k]
    side = "left" if -rel[0] * math.sin(line.heading[k]) + rel[1] * math.cos(line.heading[k]) > 0 else "right"
    m_tags = main.get("tags") or {}
    # Where the ramp would have been drawn on its own, as metres along its line from the join: its stub runs out to
    # there from the nose, MERGE_STUB_MIN_M at least.
    along = shapely.LineString(ramp_line)
    d_end = max(float(along.project(shapely.Point(p))) for p in np.asarray(link_rec["rows"]["xy"], float)[[0, -1]])
    r = {"id": mid, "xy": j_xy.tolist(), "at_m": float(at), "line": ramp_line.tolist(), "side": side,
         "kind": _ramp_kind(link, toward), "highway": link.get("highway"), "name": link.get("name"),
         "tags": link.get("tags") or {}, "closure": None, "way_id": link.get("way_id"),
         "main": {"way_id": main.get("way_id"), "highway": main.get("highway"), "maxspeed": m_tags.get("maxspeed"),
                  "oneway": m_tags.get("oneway"), "lane_markings": m_tags.get("lane_markings")}}

    def candidate(i0: int, i1: int, stub_m: float):
        c, section = _main_arrays(line, z_s, look, i0, i1)
        try:
            return ramps_core._candidate(r | {"stub_m": stub_m}, stubs._Mainline(c, section), dem_sample,
                                         width_factor)
        except (ValueError, IndexError, shapely.errors.GEOSException):
            return None, "geometry"

    cand, _ = candidate(0, len(line.s) - 1, ramps_core.STUB_M)
    if cand is None:
        return None
    nose_d = cand.record["rows_from_m"] + cand.record["ribbon_from_m"]
    stub_m = max(d_end - nose_d, MERGE_STUB_MIN_M)
    # Clear of the route's own ground: the stub stops short of it, as the ramp under the bridge did (`build`).
    p = np.asarray(ramp_line, float)
    ok = d_line >= nose_d
    st, off, inside = route.project(float(main_rec["station_m"]), p[ok])
    gap = np.abs(off) - route.half_at(st, off) - (mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1]) - (
        look["width_m"] / 2 + mesh.VERGE_M + CLEAR_M)
    hit = np.flatnonzero(inside & (gap < 0) & (np.abs(st - main_rec["station_m"]) > MERGE_UNDER_DECK_M))
    if len(hit):
        stub_m = min(stub_m, float(d_line[ok][hit[0]]) - nose_d - ROW_M)
    if stub_m < ramps_core.MIN_RIBBON_M:
        return None
    # The major road's rows: as planned, and on over the whole mouth, MERGE_PAD_ROWS past it at least and on to
    # MERGE_CARRY_M where its ground keeps clear of the route's and the other roads' (`_carry_clear`).
    lo, hi = cand.record["mouth"]["rows"]
    a0, b0 = (float(x) for x in np.asarray(main_rec["rows"]["s"], float)[[0, -1]])
    last = len(line.s) - 1
    i0 = int(max(min(int(round(a0)), lo - MERGE_PAD_ROWS), 0))
    i1 = int(min(max(int(round(b0)), hi + MERGE_PAD_ROWS), last))
    clear = _carry_clear(line, road_m, look["width_m"] / 2, route, float(main_rec["station_m"]), blocking, roads)
    carry = int(round(MERGE_CARRY_M))
    i0, i1 = _carried(clear, i0, i1, min(lo - carry, int(line.at - VIEW_REACH_M)),
                      max(hi + carry, int(line.at + VIEW_REACH_M)))
    cand, _ = candidate(i0, i1, stub_m)
    if cand is None:
        return None
    rec = cand.record
    ss = line.s[i0:i1 + 1]
    rows = _rows_record(line, ss, z_s)
    rows["xy"], rows["z"] = _r3(line.xy[i0:i1 + 1]), _r3(z_s[i0:i1 + 1])  # exactly the mainline's the ramp is on
    w = look["width_m"] / 2
    main_new = {**main_rec, "rows": rows, "length_m": round(float(ss[-1] - ss[0]), 1),
                "outline": _r2(np.asarray(_paved(rows, w).exterior.coords)[:-1]), "row_m": 1.0}
    merge = {**rec, "id": mid, "road": main_rec["id"], "crossing": link.get("id"), "station_m": link_rec["station_m"],
             "label": link_rec.get("label"), "rank": link_rec["rank"], "replaces": link_rec,
             "island_outline": rec["island"]["outline"]}
    return merge, main_new


def _carry_clear(line: _Line, road: dict, half: float, route: _Route, at: float, blocking: shapely.Geometry | None,
                 roads: shapely.Geometry | None) -> np.ndarray:
    """Whether a road under the route's bridge can be carried on over each of its rows (`line`'s stations, `half` its
    half width): clear of the route's ground (past MERGE_UNDER_DECK_M from its crossing at `at`, as a ramp's stub
    keeps, `_merge`) and of `blocking`, its road, verge and skirt; its road and verge clear of `roads`' paved ground
    and their verges (two roads' skirts share the ground between them); and not on another bridge or in a tunnel along
    it (`road`, its line's `ways`), where the DEM's ground isn't the road's."""
    st, off, inside = route.project(at, line.xy, reach=3 * VIEW_REACH_M)
    gap = np.abs(off) - route.half_at(st, off) - (mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1]) - (
        half + mesh.VERGE_M + CLEAR_M)
    clear = ~(inside & (gap < 0) & (np.abs(st - at) > MERGE_UNDER_DECK_M))
    nrm = cl.normals(line.heading)
    for ground, reach in ((blocking, half + mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1] + CLEAR_M),
                          (roads, half + 2 * mesh.VERGE_M + CLEAR_M)):
        if ground is None or ground.is_empty:
            continue
        segs = shapely.linestrings(np.stack([line.xy - nrm * reach, line.xy + nrm * reach], axis=1))
        clear &= ~shapely.intersects(shapely.buffer(segs, ROW_M / 2 + CLEAR_M, cap_style="flat"), ground)  # as `build`
    for w in road["ways"]:
        if w.get("bridge") or w.get("tunnel"):
            a, b = sorted((line.to_s(w["from_m"]), line.to_s(w["to_m"])))
            clear &= (line.s < a - FILL_PAD_M) | (line.s > b + FILL_PAD_M)
    return clear


def _carried(clear: np.ndarray, i0: int, i1: int, lo: int, hi: int) -> tuple[int, int]:
    """Rows i0 to i1 carried on either way while the next row is `clear`, to rows `lo` and `hi` at most."""
    while i0 > max(lo, 0) and clear[i0 - 1]:
        i0 -= 1
    while i1 < min(hi, len(clear) - 1) and clear[i1 + 1]:
        i1 += 1
    return i0, i1


def _carry_on(roads: list[dict], merges: list[dict], by_id: dict, route: _Route, dem_sample,
              keep_off: list[np.ndarray]) -> list[dict]:
    """The roads under the route's bridges carried on past REACH_M to VIEW_REACH_M from their crossings, where they're
    clear (`_carry_clear`), major roads first: rows ROW_M apart added at either end, those planned kept as they are,
    `core` their first and last. A road a ramp merges beside is carried on already (`_merge`), and a ramp's own road is
    left at REACH_M (it soon meets another). The mesh stage draws none of the rows added on their own (`build`)."""
    blocking = shapely.union_all([shapely.Polygon(o).buffer(0) for o in keep_off if len(o) >= 3])
    ramps = [shapely.Polygon(m[k]).buffer(0) for m in merges for k in ("outline", "island_outline")]
    out = {r["id"]: r for r in roads}
    for r in sorted(roads, key=lambda r: (r["rank"], r["id"])):
        if r.get("merges") or str(r.get("highway") or "").endswith("_link"):
            continue
        crossing = by_id[r["crossings"][0]]
        road = _road_line(crossing)
        line = _smoothed(road)
        z_s, _ = _heights(line, dem_sample, humps_at=line.at, road=crossing)
        others = shapely.union_all([shapely.Polygon(o["outline"]).buffer(0) for o in out.values() if o["id"] != r["id"]]
                                   + ramps)
        half = r["width_m"] / 2
        clear = _carry_clear(line, road, half, route, r["station_m"], blocking, others)
        ss = np.asarray(r["rows"]["s"], float)
        i0, i1 = _carried(clear, int(math.floor(ss[0])), min(int(math.ceil(ss[-1])), len(clear) - 1),
                          int(line.at - VIEW_REACH_M), int(line.at + VIEW_REACH_M))
        before = ss[0] - ROW_M * np.arange(int((ss[0] - line.s[i0]) / ROW_M), 0, -1)
        after = ss[-1] + ROW_M * np.arange(1, int((line.s[i1] - ss[-1]) / ROW_M) + 1)
        if not len(before) and not len(after):
            continue
        more = [_rows_record(line, x, z_s) for x in (before, after)]
        rows = {k: more[0][k] + r["rows"][k] + more[1][k] for k in r["rows"]}
        out[r["id"]] = {**r, "rows": rows, "core": [len(before), len(before) + len(ss) - 1],
                        "length_m": round(rows["s"][-1] - rows["s"][0], 1),
                        "outline": _r2(np.asarray(_paved(rows, half).exterior.coords)[:-1])}
    return [out[r["id"]] for r in roads]


def _merges(roads: list[dict], by_id: dict, route: _Route, dem_sample, width_factor: float,
            keep_off: list[np.ndarray] | None = None) -> tuple[list, list]:
    """The ramps under the route's bridges that run beside a major road there and merge into it or leave it, drawn
    with it as one surface (`_merge`), and the roads as they are to be drawn: each such ramp's own record out (its
    merge holds it, `replaces`, to draw as before should the merge fail to build), its major road's carried on over the
    mouth."""
    merges = []
    out = list(roads)
    for link_rec in sorted(roads, key=lambda r: (-r["rank"], r["id"])):
        if not str(link_rec.get("highway") or "").endswith("_link"):
            continue
        link = by_id.get(link_rec["crossings"][0])
        mine = shapely.Polygon(link_rec["outline"]).buffer(mesh.VERGE_M + CLEAR_M)
        for main_rec in sorted((r for r in out if r is not link_rec and r["rank"] < link_rec["rank"]
                                and r["kind"] == "under" and not r.get("merges")),
                               key=lambda r: (r["rank"], r["id"])):
            if not mine.intersects(shapely.Polygon(main_rec["outline"])):
                continue
            others = [np.asarray(r["outline"], float) for r in out if r is not link_rec and r is not main_rec]
            blocking, beside = (shapely.union_all([shapely.Polygon(o).buffer(0) for o in ground if len(o) >= 3])
                                for ground in (list(keep_off or []), others))
            got = _merge(link_rec, main_rec, link, by_id.get(main_rec["crossings"][0]), route, dem_sample,
                         width_factor, MERGE_ID_BASE + len(merges), blocking, beside)
            if got is None:
                continue
            merge, main_new = got
            # Clear of every other road drawn under the route's bridges.
            others = [shapely.Polygon(r["outline"]) for r in out if r is not link_rec and r is not main_rec]
            body = shapely.unary_union([shapely.Polygon(merge["outline"]).buffer(mesh.VERGE_M),
                                        shapely.Polygon(merge["island_outline"]).buffer(0)])
            if any(body.intersects(o.buffer(mesh.VERGE_M + CLEAR_M)) for o in others):
                continue
            merges.append(merge)
            out = [main_new | {"merges": [merge["id"]]} if r is main_rec else r for r in out if r is not link_rec]
            break
    return merges, out


def _grown(outlines: list[np.ndarray], by: float) -> shapely.Geometry | None:
    """The polygons `outlines` grown by `by`, as one prepared geometry; None with none."""
    if not outlines:
        return None
    geom = shapely.union_all([shapely.Polygon(o).buffer(by) for o in outlines])
    shapely.prepare(geom)
    return geom


def summary(doc: dict) -> dict:
    """What a plan, or the meshes as built, holds, for the stage's summary."""
    out = {"roads": {kind: sum(r["kind"] == kind for r in doc["roads"]) for kind in ("under", "approach")},
           "decks": len(doc["decks"])}
    if doc.get("merges"):
        out["merges"] = len(doc["merges"])
    signed = [f"{describe(d)}, {d['signed_m']:g} m" for d in doc["decks"] if d.get("height_from") == "signed"]
    if signed:
        out["drawn_at_signed_height"] = signed
    if doc.get("skipped"):
        out["skipped"] = {}
        for k in doc["skipped"]:
            out["skipped"][k["reason"]] = out["skipped"].get(k["reason"], 0) + 1
    if doc.get("left_out"):
        out["left_out"] = len(doc["left_out"])
    return out


def describe(item: dict) -> str:
    """How the build's warnings name a crossing road, a deck or one left out (`dem_age.label`)."""
    if item.get("label"):
        return item["label"]
    name = item.get("name") or "an unnamed road"
    return f"{name} ({item.get('highway')}) at {item['station_m'] / 1000:.2f} km"


def dem_covered(doc: dict | None) -> set:
    """The crossings whose bridge was left out on the profile stage's word (`core.dem_age`). `warnings` says so for
    them, with what was left out, so the profile stage's own line for them isn't repeated."""
    return {i for k in (doc or {}).get("skipped") or [] if k.get("dem_age")
            for i in (k.get("crossings") or [k.get("crossing")])}


def warnings(doc: dict | None, built: dict | None = None) -> list[str]:
    """The build's warnings about crossing roads: those drawn, and each one left out with the reason."""
    out = []
    if not doc:
        return out
    shown = built or doc
    under = [r for r in shown["roads"] if r["kind"] == "under"]
    if under:
        out.append(f"{len(under)} road{'s' if len(under) != 1 else ''} drawn under the route's bridges, out of reach: "
                   + "; ".join(describe(r) for r in under))
    if shown.get("merges"):
        n = len(shown["merges"])
        out.append(f"{n} ramp{'s' if n != 1 else ''} under the route's bridges drawn merging with the road beside "
                   "it, as one surface with its taper and gore: "
                   + "; ".join(f"{describe(m)} ({m['kind']}, its nose {m['taper']['nose_m']:.0f} m along "
                               f"the road)" for m in shown["merges"]))
    if shown["decks"]:
        out.append(f"{len(shown['decks'])} bridge{'s' if len(shown['decks']) != 1 else ''} drawn over the route, "
                   "visual only, with colliders on their piers and abutments: "
                   + "; ".join(f"{describe(d)}, {d['clearance_m']:.1f} m clear"
                               + (f" (drawn at its signed height, {d['signed_m']:g} m)"
                                  if d.get("height_from") == "signed" else "") for d in shown["decks"]))
    # Bridges the elevation data doesn't hold, worded as `dem_age` words them; those that read the same (a highway's two
    # decks over the route) share a line.
    same: dict[tuple, list[dict]] = {}
    for k in doc.get("skipped") or []:
        if k["reason"] == IN_TUNNEL:
            continue
        if k["reason"] in DEM_REASONS:
            same.setdefault((describe(k), k["relation"], k["reason"]), []).append(k)
            continue
        then = LEFT_OUT[k["relation"]]
        if k["reason"] == "low_clearance":
            signed = k.get("signed_m")
            why = ""
            if signed is not None and signed < crossings_core.SIGNED_FLOOR_M:
                why = (f" (the route is signed for only {signed:g} m there: under "
                       f"{crossings_core.SIGNED_FLOOR_M:g} m, a sign is taken for a slip)")
            elif signed is not None:
                why = f" (the route is signed for {signed:g} m there)"
            out.append(f"{describe(k)}: its underside would clear the route by only {k['clearance_m']:.1f} m, under "
                       f"the {CLEARANCE_M:g} m needed{why}, so {then}.")
        else:
            out.append(f"{describe(k)}: {REASONS[k['reason']]}, so {then}.")
    for (name, relation, reason), group in same.items():
        k = group[0]
        ways = len({g.get("way_id") for g in group})  # one way crossing twice (a loop) is one bridge
        then = LEFT_OUT[relation]
        if ways > 1:
            name += f" ({ways} {'decks' if relation == 'over' else 'roads'})"
            then = "their decks are left out" if relation == "over" else "the roads under it are left out"
        if k.get("dem_detail"):
            detail = k["dem_detail"]
        elif relation == "under":
            detail = f"the route's deck stands {k.get('gap_m', 0.0):.1f} m above the ground under it"
        else:
            detail = f"its underside would clear the route by {k.get('clearance_m', 0.0):.1f} m"
        out.append(dem_age.warning(name, coarse=DEM_REASONS[reason], then=then, detail=detail))
    for k in (built or {}).get("left_out") or []:
        what = "it isn't drawn" if k["kind"] == "under" else "the road beyond one end of its bridge isn't drawn"
        out.append(f"{describe(k)}: {k['why']}, so {what}.")
    return out


def zone(doc: dict | None, beyond_m: float) -> shapely.Geometry | None:
    """The ground to keep clear of trees, buildings and power-line supports: every crossing road's carriageway widened
    by `beyond_m` either side, and every deck's plan, whole. None without any."""
    if not doc:
        return None
    parts = [shapely.LineString(np.asarray(r["rows"]["xy"], float)).buffer(r["width_m"] / 2 + beyond_m,
                                                                          cap_style="flat")
             for r in doc["roads"] if len(r["rows"]["xy"]) > 1]
    parts += [shapely.Polygon(d["outline"]).buffer(beyond_m) for d in doc["decks"]]
    for m in doc.get("merges") or []:  # a merging ramp's mouth, its nose island whole
        parts += [shapely.Polygon(m["outline"]).buffer(beyond_m), shapely.Polygon(m["island_outline"]).buffer(0)]
    return shapely.unary_union(parts) if parts else None


def centres(doc: dict | None) -> np.ndarray | None:
    """Every crossing road's centreline points, which the route's skirt is held short of (`stubs.mainline_caps`), as
    it is of a stub's: None without any."""
    if not doc or not doc["roads"]:
        return None
    return np.vstack([np.asarray(r["rows"]["xy"], float) for r in doc["roads"]]
                     + [np.asarray(m["rows"]["xy"], float) for m in doc.get("merges") or []])


# -- the ground under the decks ---------------------------------------------------------------------------------------

class GroundUnderDecks:
    """A DEM whose `sample` is held below each deck: under its open span UNDER_CLEAR_M below its underside, and under
    its ends (between an abutment's face and the bridge's end, rising over ABUT_RAMP_M) TOP_CLEAR_M below its top, out
    to CLAMP_BEYOND_M beyond its edges. Everything else is the DEM's (`water.lowered` does the same under water)."""

    def __init__(self, dem, decks: list[dict]):
        self._dem = dem
        self._decks = []
        for d in decks:
            xy = np.asarray(d["rows"]["xy"], float)
            ss = np.asarray(d["rows"]["s"], float)
            top = np.asarray(d["rows"]["z"], float)
            fa, fb = (int(a["face_row"]) for a in d["abutments"])
            low = top - float(d["depth_m"]) - UNDER_CLEAR_M
            high = top - TOP_CLEAR_M
            t = ss - ss[0]
            ta, tb = t[fa], t[fb]
            ramp = np.clip(np.maximum(ta - t, t - tb) / ABUT_RAMP_M, 0.0, 1.0)
            limit = low + (high - low) * ramp
            poly = shapely.LineString(xy).buffer(float(d["deck_half_m"]) + CLAMP_BEYOND_M, cap_style="flat")
            shapely.prepare(poly)
            self._decks.append((poly, xy, np.asarray(d["rows"]["heading"], float), t, limit))

    def __getattr__(self, name):
        return getattr(self._dem, name)

    def limit(self, x, y) -> np.ndarray:
        """The height the ground is held under at each point: inf away from every deck."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        flat = np.column_stack([x.ravel(), y.ravel()])
        out = np.full(len(flat), np.inf)
        for poly, xy, hd, t, limit in self._decks:
            inside = shapely.contains_xy(poly, flat[:, 0], flat[:, 1])
            if not inside.any():
                continue
            p = flat[inside]
            _, k = cKDTree(xy).query(p)
            u = np.column_stack([np.cos(hd[k]), np.sin(hd[k])])
            along = t[k] + ((p - xy[k]) * u).sum(axis=1)
            out[inside] = np.minimum(out[inside], np.interp(along, t, limit))
        return out.reshape(x.shape)

    def sample(self, x, y):
        h = self._dem.sample(x, y)
        return np.minimum(h, self.limit(x, y))


# -- the meshes -------------------------------------------------------------------------------------------------------

@dataclass
class Built:
    """The crossing roads' meshes, and what the terrain needs to make room for them."""

    meshes: list[Mesh]  # roads (1ROAD_X / 1GRAVEL_X / 1DIRT_X) and verges (1GRASS_X), packed by material per WINDOW_M
    ribbons: list[mesh.Ribbon]  # for the terrain's footprint
    edges: list[tuple[np.ndarray, np.ndarray]]  # their first rows' road vertices, which the footprint needs too
    pieces: list[dict]  # what was drawn: road id, the plan's rows (first and last) and its ribbon's outline
    left_out: list[dict]  # roads with no piece drawn, and why
    stats: dict = field(default_factory=dict)
    # The ramps merging beside a road drawn with it (`_merges`): each ribbon's own verge-and-skirt cut (None but for a
    # road with a ramp's mouth and the ramps' own ribbons, `mesh.Footprint.ribbon_cuts`), the throats', verges' and
    # islands' outlines and outer edges, the nose's points that face no terrain, the merges drawn and those that
    # couldn't be, by id, with why (their ramps then drawn on their own, as before).
    cuts: list = field(default_factory=list)
    patches: list = field(default_factory=list)
    interior: set = field(default_factory=set)
    merged: list = field(default_factory=list)
    unmerged: dict = field(default_factory=dict)
    fades: list = field(default_factory=list)  # the far ends that fade into the ground (`_fade`, drawn by `fade_meshes`)


def _rays_to(obstacles, xy: np.ndarray, nrm: np.ndarray, start: np.ndarray, length: float) -> np.ndarray:
    """Distance from each centreline point, along its normal, to where it first meets `obstacles`, looking from
    `start` metres out to `length`: inf where it meets nothing."""
    a = xy + nrm * start[:, None]
    b = xy + nrm * (start + length)[:, None]
    rays = shapely.linestrings(np.stack([a, b], axis=1))
    hit = shapely.intersection(rays, obstacles)
    d = shapely.distance(shapely.points(xy), hit)
    return np.where(np.isfinite(d) & ~shapely.is_empty(hit), d, np.inf)


def _verges(sections: np.ndarray, obstacles, xy: np.ndarray, nrm: np.ndarray, half: float,
            blocked: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Each row's verge on either side, narrowed where only it would reach `obstacles`, and the rows still `blocked`:
    those with no room for even MIN_VERGE_M of it and the least of a skirt (CLEAR_M). `sections`: each row's ground,
    as wide as its full verges need. Without this a road passing 1.2 m off the route's own ground at its bridge was
    broken for 10 m, with grass across it (Southern Outlet under Summerleas Road, Dec 2026)."""
    verge = {side: np.full(len(xy), mesh.VERGE_M) for side in "LR"}
    still = blocked.copy()
    for i in np.flatnonzero(blocked):
        still[i] = False
        for part in shapely.get_parts(shapely.intersection(sections[i], obstacles)):
            off = (shapely.get_coordinates(part) - xy[i]) @ nrm[i]
            if off.min() < 0 < off.max():
                still[i] = True
                break
            side = "L" if off.max() > 0 else "R"
            verge[side][i] = min(verge[side][i], float(np.abs(off).min()) - half - CLEAR_M)
        still[i] |= min(verge["L"][i], verge["R"][i]) < MIN_VERGE_M
    verge = {side: np.where(still, mesh.VERGE_M, v) for side, v in verge.items()}
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    for side, v in verge.items():
        for i in np.flatnonzero(v < mesh.VERGE_M):
            v[:] = np.minimum(v, v[i] + VERGE_TAPER * np.abs(along - along[i]))
    return verge, still


def _skirts_beside(obstacles, xy: np.ndarray, nrm: np.ndarray, half: float, verge: np.ndarray) -> np.ndarray:
    """How far out each row's skirt may reach (inf where nothing says) on the side `nrm` points to, near where its
    `verge` is narrowed: short of any of `obstacles` as far as the next row either way, since a corner between two rows
    meets neither row's own line (`_rays_to`)."""
    out = np.full(len(xy), np.inf)
    rows = np.flatnonzero(verge < mesh.VERGE_M)
    reach = half + mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1]
    strips = shapely.buffer(shapely.linestrings(np.stack([xy[rows] + nrm[rows] * half, xy[rows] + nrm[rows] * reach],
                                                         axis=1)), ROW_M, cap_style="flat")
    for i, hit in zip(rows, shapely.intersection(strips, obstacles)):
        if not hit.is_empty:
            out[i] = float(((shapely.get_coordinates(hit) - xy[i]) @ nrm[i]).min()) - CLEAR_M
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _fade(ss: np.ndarray, a: int, b: int, style: str, surface: str, last: bool, busy: np.ndarray) -> dict | None:
    """Where the far end of a road drawn on its rows a to b (exclusive; stations `ss`) starts to fade into the ground:
    `last` for the end at row b, else the one at row a. The road itself stops there, its ground runs on in grass, and
    `fade_meshes` lays a strip over that. `busy`: rows a ramp's mouth takes. None where there's no room for it.

    The strip's texture (`textures.road_fade`) starts on a whole repeat of the road's own, so its centre line's dashes
    run on in step: `from_s` is that station, just before the row the strip starts at."""
    tile = sec.tile_m(surface, textures.ROAD_TILE_M, textures.GRAVEL_TILE_M)
    if ss[b - 1] - ss[a] < FADE_RUN_M:
        return None
    if last:
        start = math.ceil((ss[b - 1] - textures.ROAD_FADE_M) / tile) * tile
        row = int(np.searchsorted(ss, start - 1e-6))
        clear = not busy[max(row - FADE_CLEAR_ROWS, a):b].any() and row > a + MIN_ROWS
    else:
        # Outwards from here the stations run down, so the dash (the first DASH_M of a repeat) is met far end first.
        phase = textures.DASH_M if style == "road" else 0.0
        start = math.floor((ss[a] + textures.ROAD_FADE_M - phase) / tile) * tile + phase
        row = int(np.searchsorted(ss, start + 1e-6)) - 1
        clear = not busy[a:row + FADE_CLEAR_ROWS + 1].any() and row < b - 1 - MIN_ROWS
    return {"row": row, "from_s": float(start), "last": last, "style": style} if clear else None


def _ease_out(rb: mesh.Ribbon, s: np.ndarray, end_s: float, ground_sample) -> None:
    """The ribbon `rb` (rows at stations `s`) eased into the land over the last FADE_EASE_M before `end_s`, where its
    road has all but faded: a cutting that ends with its road leaves a notch in the bank."""
    w = np.clip(1.0 - np.abs(end_s - s) / FADE_EASE_M, 0.0, 1.0)
    rows = np.flatnonzero(w > 0)
    w = (w * w * (3 - 2 * w))[rows, None]
    rb.h[rows] += w * (np.asarray(ground_sample(rb.e[rows], rb.n[rows]), float) - rb.h[rows])


def _split_across(pos: np.ndarray, share: np.ndarray, keep: np.ndarray | None) -> list:
    """A strip beside a road (`pos`: rows, columns from the road out, 3; `keep`: the quads between rows to draw, all
    with None) in two along a line `share` of the way out at each row: [inside, outside], each (vertices, triangles)
    or None if there's nothing of it."""
    nr, nc = pos.shape[:2]
    out = np.zeros((nr, nc))
    out[:, 1:] = np.cumsum(np.hypot(*np.moveaxis(np.diff(pos[..., :2], axis=1), -1, 0)), axis=1)
    line = share[:, None] * out[:, -1:]
    parts = []
    for at in (np.minimum(out, line), np.maximum(out, line)):
        p = np.stack([[np.interp(at[i], out[i], pos[i, :, c]) for i in range(nr)] for c in range(3)], axis=-1)
        p = np.where((at == out)[..., None], pos, p).reshape(-1, 3)
        tri = mesh._grid_triangles(nr, nc)
        if keep is not None:
            tri = tri[np.tile(np.repeat(keep, nc - 1), 2)]
        a, b, c = (p[tri[:, i], :2] for i in range(3))
        tri = tri[np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) > 1e-6]
        used, idx = np.unique(tri, return_inverse=True)
        parts.append((p[used], idx.reshape(-1, 3)) if len(tri) else None)
    return parts


def fade_meshes(built: Built | None, frame: LocalFrame) -> tuple[list[Mesh], dict]:
    """The far ends of the roads carried on out of view (`Built.fades`), each a strip of road that fades out along its
    length (`textures.road_fade`, blended), and their materials. A road that stops in a paddock 250 m off is seen from
    the route's bridge by its square end, asphalt against grass; its last metres fading out leave no edge to see (Dec
    2026). The strip is the road's own surface carried on, and visual only: the ground it was built on is there under
    it, in grass (`build`). Draped on the terrain instead, with no road cut into it, a strip climbed the bank by up to
    1.9 m in a cutting (in game, Southern Outlet)."""
    if built is None or not built.fades:
        return [], {}
    meshes, materials = [], {}
    for k, f in enumerate(built.fades):
        rows, cols = f["e"].shape
        pos = frame.to_ac(f["e"], f["n"], f["h"]).reshape(-1, 3)
        uv = np.column_stack([np.tile(np.linspace(0.0, 1.0, cols), rows),
                              np.repeat(np.abs(f["s"] - f["from_s"]) / textures.ROAD_FADE_M, cols)])
        name = f["style"] + FADE_SUFFIX
        materials[name] = Material(name, texture=mesh.ROAD_TEXTURE[f["style"]] + FADE_SUFFIX, kind="alpha_blend")
        meshes.append(mesh._mesh(f"{FADE_MESH}{k:03d}", name, pos, mesh._grid_triangles(rows, cols), uv))
    return meshes, materials


def build(doc: dict, taken: shapely.Geometry, frame: LocalFrame, ground_sample, *, skirt: bool,
          others_xy: np.ndarray | None = None, hold=None) -> Built:
    """The crossing roads' ribbons and meshes, from the plan (`doc`), keeping off `taken` (the ground the route, its
    stubs and roundabouts take, `mesh.terrain_region`) and off each other, major roads first. `others_xy`: other
    roads' centreline points their skirts stop short of, as a stub's do (`stubs.side_caps`). With `skirt` False
    (ground classes) the verge meshes are the 2 m verge alone, and the skirts go with the terrain. `hold`: called with
    each ribbon before its meshes and outline are taken, to lower its ground in place where it reaches under the route's
    open decks (`bridges.Decks.hold`)."""
    from mapcreator.core import stubs

    from mapcreator.core import ramps as ramps_core

    # Major roads first; a road a ramp merges beside before the others of its class, since it must be drawn whole.
    order = lambda r: (r["rank"], not r.get("merges"), -r["length_m"], r["id"])  # noqa: E731
    roads = sorted(doc["roads"], key=order)
    merges: dict[int, list[dict]] = {}
    for m in doc.get("merges") or []:
        merges.setdefault(m["road"], []).append(m)
    centres = {r["id"]: np.asarray(r["rows"]["xy"], float) for r in roads}
    for m in doc.get("merges") or []:  # the ramps' own ribbons, from their noses
        centres[("merge", m["id"])] = np.asarray(m["rows"]["xy"], float)[int(m["ribbon_from_m"]):]
    standing = {d["id"]: structure(d) for d in doc.get("decks") or []}
    taken = taken if taken is not None and not taken.is_empty else shapely.Polygon()
    shapely.prepare(taken)
    obstacles = taken
    full = mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1]
    pieces, left_out, ribbons, edges = [], [], [], []
    out = Built([], ribbons, edges, pieces, left_out)
    extra_meshes: list[Mesh] = []
    grass: dict[int, list] = {}
    under: dict[int, list] = {}
    road_parts: dict[tuple[str, int], list] = {}

    def unmerge(mine: list[dict], why: str) -> None:
        """Merges that can't be built: each ramp drawn on its own instead, as it was before them."""
        for m in mine:
            out.unmerged[m["id"]] = why
            centres.pop(("merge", m["id"]), None)
            centres[m["replaces"]["id"]] = np.asarray(m["replaces"]["rows"]["xy"], float)
            roads.append(m["replaces"])
        roads.sort(key=order)

    while roads:
        r = roads.pop(0)
        mine = merges.pop(r["id"], [])
        rows = r["rows"]
        xy = np.asarray(rows["xy"], float)
        z = np.asarray(rows["z"], float)
        hd = np.asarray(rows["heading"], float)
        k = np.asarray(rows["curvature"], float)
        ss = np.asarray(rows["s"], float)
        half = float(r["width_m"]) / 2
        nrm = cl.normals(hd)
        reach = half + mesh.VERGE_M + CLEAR_M
        segs = shapely.linestrings(np.stack([xy - nrm * reach, xy + nrm * reach], axis=1))
        shapely.prepare(obstacles)
        sections = shapely.buffer(segs, ROW_M / 2 + CLEAR_M, cap_style="flat")
        verge, blocked = _verges(sections, obstacles, xy, nrm, half, shapely.intersects(sections, obstacles))
        # An approach keeps its road off the other bridges' piers and abutments: a deck keeps off only the approaches
        # of the roads drawn before or with its own (`plan`).
        walled = np.zeros(len(xy), bool)
        near = [g for k, g in standing.items() if k != r.get("deck") and g is not None]
        if r["kind"] == "approach" and near:
            across = shapely.buffer(shapely.linestrings(np.stack([xy - nrm * half, xy + nrm * half], axis=1)),
                                    ROW_M / 2, cap_style="flat")
            paved = shapely.intersection(across, shapely.Polygon(r["outline"]).buffer(0))
            walled = shapely.intersects(paved, shapely.union_all(near)) & ~blocked
        others = [centres[o] for o in centres if o != r["id"]]
        if others_xy is not None and len(others_xy):
            others.append(np.asarray(others_xy, float))
        others_pts = np.vstack(others) if others else np.zeros((0, 2))
        by_route = shapely.intersects(sections, taken)
        why = ("it runs too close beside another road drawn there" if (blocked & ~by_route).any()
               else "it would run into another bridge's abutment or pier" if walled.any()
               else "there's no room for it beside the route's own ground")
        drawn = False
        runs = _runs(~(blocked | walled))
        if r.get("core"):  # the rows it's carried on over (`_carry_on`) only where they run on from the rest of it
            runs = [(a, b) for a, b in runs if a <= r["core"][1] and b > r["core"][0]]
        if mine and runs != [(0, len(xy))]:  # a ramp's mouth needs the road whole, every row as planned
            unmerge(mine, "the road it runs beside isn't drawn whole")
            mine = []
        runs = [(a, b) for a, b in runs if b - a >= MIN_ROWS]
        for a, b in list(runs):
            sel = slice(a, b)
            cap_l, cap_r = stubs.side_caps(xy[sel], nrm[sel], others_pts, stubs.REACH_M)
            ray_l = _rays_to(obstacles, xy[sel], nrm[sel], half + verge["L"][sel], full)
            ray_r = _rays_to(obstacles, xy[sel], -nrm[sel], half + verge["R"][sel], full)
            cap_l = np.minimum.reduce([cap_l, ray_l - CLEAR_M,
                                       _skirts_beside(obstacles, xy[sel], nrm[sel], half, verge["L"][sel])])
            cap_r = np.minimum.reduce([cap_r, ray_r - CLEAR_M,
                                       _skirts_beside(obstacles, xy[sel], -nrm[sel], half, verge["R"][sel])])
            crown = np.full(b - a, float(r["crown"]))
            hw = np.full(b - a, half)
            narrow = {f"verge_{side.lower()}": (np.where(v[sel] < mesh.VERGE_M, v[sel], np.nan), -v[sel] * mesh.VERGE_FALL)
                      for side, v in verge.items() if (v[sel] < mesh.VERGE_M).any()}
            rb = mesh.build_ribbon(xy[sel], z[sel], hd[sel], k[sel], hw, hw, crown, crown, ground_sample,
                                   skirt_cap_l=cap_l, skirt_cap_r=cap_r, **narrow)
            if hold is not None:
                hold(rb)
            outline, _ = mesh._outline(rb)
            poly = shapely.Polygon(outline).buffer(0)
            if not poly.is_valid or poly.is_empty or poly.intersection(obstacles).area > 0.05:
                why = "it would overlap the ground the route or another road takes"
                unmerge(mine, "the road it runs beside isn't drawn")
                mine = []
                continue
            # The ramps beside it (`ramps._build_one`, as the route's slip ramps): its own verge and skirt cut across
            # each one's mouth, its edge line broken over its taper.
            own_cut = {"L": np.zeros(b - a - 1, bool), "R": np.zeros(b - a - 1, bool)}
            edge_break = {"L": np.zeros(b - a, bool), "R": np.zeros(b - a, bool)}
            built_merges = []
            for m in mine:
                rest = [v for key, v in centres.items() if key not in (r["id"], ("merge", m["id"]))]
                rest_pts = np.vstack(rest + ([np.asarray(others_xy, float)] if others_xy is not None else [])) \
                    if rest or others_xy is not None else np.zeros((0, 2))
                # Built with the taper's verge; where only that would run into other ground (the route's own beside
                # its bridge's abutment), again without it, the terrain meeting the throat's edge.
                why = None
                for verge in (True, False):
                    try:
                        got = ramps_core._build_one(m | {"taper_verge": verge}, rb, frame, ground_sample, skirt,
                                                    rest_pts, f"XM{int(m['id']) - MERGE_ID_BASE}_")
                    except (ValueError, KeyError, IndexError, shapely.errors.GEOSException) as e:
                        why = f"{type(e).__name__}: {e}"
                        break
                    m_meshes, sb, sb_cut, m_patches, m_edges, (side, lo, hi, br0, br1), m_interior, _ = got
                    names = ["throat"] + (["taper's verge"] if verge else []) + ["nose island"]
                    parts = list(zip(names, m_patches)) + [("ramp's ribbon", mesh._outline(sb)[0])]
                    where = []
                    for what, q in parts:
                        hit = shapely.Polygon(q).buffer(0).intersection(obstacles)
                        if hit.area > 0.05:
                            x, y = hit.centroid.coords[0]
                            where.append((what, f"its {what} by {hit.area:.1f} m² about ({x:.1f}, {y:.1f})"))
                    if not where:
                        break
                    if not verge or [w for w, _ in where] != ["taper's verge"]:
                        why = ("its mouth would overlap the ground the route or another road takes: "
                               + "; ".join(text for _, text in where))
                        break
                if why is not None:
                    unmerge([m], why)
                    continue
                if hold is not None:
                    hold(sb)
                taken_by = shapely.union_all([shapely.Polygon(q).buffer(0) for _, q in parts])
                if not verge:
                    out.stats.setdefault("taper_verge_left_out", []).append(m["id"])
                built_merges.append((m, m_meshes, sb, sb_cut, m_patches, m_edges, m_interior, taken_by))
                own_cut[side][lo:hi] = True
                edge_break[side][br0:br1 + 1] = True
            drawn = True
            # Its far ends, out of the way of the ramps' mouths, fade into the ground (`_fade`): from where each starts
            # the ribbon is grass, a little lower, under the strip of road drawn there (`fade_meshes`).
            r0, r1 = 0, b - a  # the ribbon's rows drawn as road,
            mown = np.ones(b - a)  # and how much of its verge is mown: tapering to none half way along a fading end
            if r["kind"] == "under":
                busy = np.zeros(len(xy), bool)
                for side in "LR":
                    busy[a:b] |= edge_break[side]
                    busy[a:b - 1] |= own_cut[side]
                for at_end, last in (((a, b) == runs[0], False), ((a, b) == runs[-1], True)):
                    fade = _fade(ss, a, b, r["style"], r["surface"], last, busy) if at_end else None
                    if fade is None:
                        continue
                    k0, rc = fade["row"] - a, rb.road_cols
                    q = np.arange(k0, b - a) if last else np.arange(k0, -1, -1)
                    end_s = float(ss[q[-1] + a])
                    _ease_out(rb, ss[sel], end_s, ground_sample)
                    out.fades.append({**fade, "road": r["id"], "s": ss[q + a], "e": rb.e[q, rc], "n": rb.n[q, rc],
                                      "h": rb.h[q, rc].copy()})
                    rb.h[q[1:], rc] -= FADE_SINK_M
                    along = np.abs(ss[q + a] - ss[k0 + a])
                    mown[q] = np.clip(1.0 - along / (along[-1] / 2.0), 0.0, 1.0)
                    r0, r1 = (r0, k0 + 1) if last else (k0, r1)
            obstacles = shapely.union(obstacles, poly)
            ribbons.append(rb)
            out.cuts.append(own_cut if built_merges else None)
            for m, m_meshes, sb, sb_cut, m_patches, m_edges, m_interior, taken_by in built_merges:
                obstacles = shapely.union(obstacles, taken_by)
                extra_meshes.extend(m_meshes)
                ribbons.append(sb)
                out.cuts.append(sb_cut)
                out.patches += m_patches
                edges.extend(m_edges)
                out.interior |= m_interior
                out.merged.append(m["id"])
            rc = rb.road_cols
            edges.append((np.column_stack([rb.e[0, rc], rb.n[0, rc]]), rb.h[0, rc].copy()))
            pieces.append({**_piece(r, a + r0, a + r1), "outline": _r2(outline)})
            window = int(float(r["station_m"]) // WINDOW_M)
            tile = sec.tile_m(r["surface"], textures.ROAD_TILE_M, textures.GRAVEL_TILE_M)
            e, n, h = rb.e[r0:r1, rc], rb.n[r0:r1, rc], rb.h[r0:r1, rc]
            nr, nc = e.shape
            u = np.tile(np.linspace(0, 1, nc), nr)
            if built_merges and not sec.is_unsealed(sec.STYLES.index(r["style"])):
                inside = textures.edge_line_u(mesh.ROAD_TEXTURE[r["style"]]) + mesh.EDGE_BREAK_MARGIN_U
                grid = u.reshape(nr, nc)
                grid[edge_break["L"][r0:r1], 0] = inside
                grid[edge_break["R"][r0:r1], nc - 1] = 1.0 - inside
            uv = np.column_stack([u, np.repeat(ss[sel][r0:r1] / tile, nc)])
            road_parts.setdefault((r["style"], window), []).append(
                (np.column_stack([e.ravel(), n.ravel(), h.ravel()]), uv, mesh._grid_triangles(nr, nc)))
            for k0, k1 in ((0, r0 + 1), (r1 - 1, b - a)):  # the ground under its fading ends
                if k1 - k0 > 1:
                    p = np.column_stack([v[k0:k1, rc].ravel() for v in (rb.e, rb.n, rb.h)])
                    under.setdefault(window, []).append((p, None, mesh._grid_triangles(k1 - k0, nc)))
            left, right = (rb.left_cols, rb.right_cols) if skirt else mesh._verge_strips(rb)
            for side, cols in (("L", left), ("R", right)):
                pos = np.stack([rb.e[:, cols], rb.n[:, cols], rb.h[:, cols]], axis=-1)
                if side == "L":  # its columns run in to the road
                    pos = pos[:, ::-1]
                # Its verge and skirt are cut across a ramp's mouth.
                for parts, got in zip((grass, under), _split_across(pos, mown, ~own_cut[side])):
                    if got is not None:
                        tri = got[1][:, ::-1] if side == "L" else got[1]
                        parts.setdefault(window, []).append((got[0], None, tri))
        if not drawn:
            left_out.append({"road": r["id"], "kind": r["kind"], "name": r.get("name"), "highway": r.get("highway"),
                             "station_m": r["station_m"], "label": r.get("label"), "why": why})
    meshes: list[Mesh] = []
    letter = {"road": "", "road_plain": "N", "gravel": "", "gravel_narrow": "N", "dirt": "", "dirt_narrow": "N"}
    for (material, window), parts in sorted(road_parts.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        key = sec.mesh_key(sec.STYLES.index(material))
        meshes += mesh.soup_meshes(f"{key}_X{window:03d}{letter[material]}", material, parts, frame)
    for window, parts in sorted(grass.items()):
        parts = [(p, frame.to_ac(p[:, 0], p[:, 1], p[:, 2])[:, [0, 2]] / 6.0, t) for p, _, t in parts]
        meshes += mesh.soup_meshes(f"1GRASS_X{window:03d}", "grass", parts, frame)
    for window, parts in sorted(under.items()):
        meshes += mesh.soup_meshes(f"1GRASS_X{window:03d}F", GRASS_MATERIAL, ground_uv(parts, frame), frame)
    meshes += extra_meshes
    stats = {"pieces": len(pieces), "left_out": len(left_out), "meshes": len(meshes),
             "vertices": int(sum(len(m.positions) for m in meshes)),
             "length_m": round(sum(p["length_m"] for p in pieces), 1)}
    if out.fades:
        stats["faded_ends"] = len(out.fades)
    if doc.get("merges"):
        stats |= {"merges": len(out.merged), "merges_unbuilt": len(out.unmerged)}
        if out.stats.get("taper_verge_left_out"):
            stats["taper_verge_left_out"] = out.stats["taper_verge_left_out"]
    out.meshes, out.stats = meshes, stats
    return out


def structure(d: dict) -> shapely.Geometry | None:
    """The ground a deck's piers and abutments stand on, with their clearance from other roads: each abutment's end
    (from its face to where its wing walls stop) OFF_ROADS_M round, each pier's column its radius and
    PIER_OFF_ROADS_M round. None with neither."""
    xy = np.asarray(d["rows"]["xy"], float)
    parts = [shapely.LineString(xy[lo:hi + 1]).buffer(float(d["deck_half_m"]) + OFF_ROADS_M, cap_style="flat")
             for lo, hi in (sorted((int(a["face_row"]), int(a["end_row"]))) for a in d["abutments"]) if hi > lo]
    parts += [shapely.Point(col).buffer(PIER_R + PIER_OFF_ROADS_M) for p in d["piers"] for col in p["columns"]]
    return shapely.union_all(parts) if parts else None


def _piece(r: dict, a: int, b: int) -> dict:
    ss = r["rows"]["s"]
    return {"road": r["id"], "kind": r["kind"], "name": r.get("name"), "highway": r.get("highway"),
            "station_m": r["station_m"], "rows": [a, b - 1], "length_m": round(float(ss[b - 1] - ss[a]), 1)}


def footprint(extra: mesh.Footprint | None, built: Built, rows: int) -> mesh.Footprint | None:
    """The terrain's footprint with the crossing roads' ribbons added (`mesh.Footprint`): their outlines bound the
    terrain, their first rows' road included (a stub's meets its throat there; these meet the terrain), and their
    skirts join it with ground classes. `extra` is the stubs' and roundabouts' (None without them); `rows` the road's
    rows."""
    if not built.ribbons:
        return extra
    if extra is None:
        extra = mesh.Footprint({"L": np.zeros(rows - 1, bool), "R": np.zeros(rows - 1, bool)}, [], [], [])
    k = len(built.ribbons)
    cuts = list(built.cuts) if len(built.cuts) == k else [None] * k
    had = list(extra.ribbon_cuts) if extra.ribbon_cuts is not None else [None] * len(extra.ribbons)
    return mesh.Footprint(
        extra.cut, list(extra.ribbons) + built.ribbons, list(extra.patches) + list(built.patches),
        list(extra.edges) + built.edges,
        ribbon_cuts=had + cuts if extra.ribbon_cuts is not None or any(x is not None for x in cuts) else None,
        open_last=list(extra.open_last) + [False] * k if extra.open_last is not None else None,
        interior=(extra.interior or set()) | built.interior if built.interior else extra.interior, spans=extra.spans)


def as_built(doc: dict, built: Built) -> dict:
    """The plan as the mesh stage drew it: each road's pieces, and those left out (`04_mesh/crossing_roads.json`)."""
    drawn = {}
    for p in built.pieces:
        drawn.setdefault(p["road"], []).append({"rows": p["rows"], "outline": p["outline"]})
    every = list(doc["roads"]) + [m["replaces"] for m in doc.get("merges") or [] if m["id"] in built.unmerged]
    roads = [{**r, "pieces": drawn[r["id"]]} for r in every if r["id"] in drawn]
    out = {**doc, "roads": roads, "left_out": built.left_out}
    if doc.get("merges"):
        out["merges"] = [m for m in doc["merges"] if m["id"] in built.merged]
        out["merges_unbuilt"] = [{"merge": k, "label": m.get("label"), "why": built.unmerged[k]}
                                 for m in doc["merges"] for k in [m["id"]] if k in built.unmerged]
    return out


# -- the decks' meshes ------------------------------------------------------------------------------------------------

class _Soup:
    """Pieces of one material in AC axes, each with its own normals (walls face sideways, the underside down)."""

    def __init__(self):
        self.pos, self.nrm, self.uv, self.tri, self.count = [], [], [], [], 0

    def grid(self, pos: np.ndarray, outward: np.ndarray, uv: np.ndarray) -> None:
        """A grid of quads (rows, cols, 3) in AC axes, each wound to face `outward` (rows, cols, 3)."""
        r, c = pos.shape[:2]
        if r < 2 or c < 2:
            return
        p = pos.reshape(-1, 3)
        o = outward.reshape(-1, 3)
        o = o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
        tri = mesh._grid_triangles(r, c)
        g = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        want = o[tri].mean(axis=1)
        flip = (g * want).sum(axis=1) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        keep = np.linalg.norm(g, axis=1) > 1e-9
        self.pos.append(p)
        self.nrm.append(o)
        self.uv.append(uv.reshape(-1, 2))
        self.tri.append(tri[keep] + self.count)
        self.count += len(p)

    def meshes(self, name: str, material: str, renderable: bool = True) -> list[Mesh]:
        if not self.tri:
            return []
        pos, nrm, uv, tri = (np.concatenate(a) for a in (self.pos, self.nrm, self.uv, self.tri))
        if len(pos) > MAX_VERTICES:
            raise ValueError(f"{name}: {len(pos)} vertices exceeds {MAX_VERTICES}")
        return [Mesh(name, material, pos.astype(np.float32), nrm.astype(np.float32), uv.astype(np.float32),
                     tri.astype(np.int64), renderable=renderable)]


def _ac_dir(e: np.ndarray, n: np.ndarray, h: np.ndarray) -> np.ndarray:
    """A direction in region axes (east, north, up) in AC axes (x east, y up, z south)."""
    return np.stack([np.asarray(e, float), np.asarray(h, float), -np.asarray(n, float)], axis=-1)


def _wall(soup: _Soup, frame: LocalFrame, xy: np.ndarray, lo: np.ndarray, hi: np.ndarray, outward: np.ndarray,
          tile: float = 2.0) -> None:
    """A vertical wall along `xy` (n, 2) from `lo` to `hi`, facing `outward` (n, 2) in plan."""
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    pos = np.stack([frame.to_ac(xy[:, 0], xy[:, 1], lo), frame.to_ac(xy[:, 0], xy[:, 1], hi)], axis=1)
    out = _ac_dir(outward[:, 0], outward[:, 1], np.zeros(len(xy)))
    uv = np.stack([np.column_stack([along / tile, lo / tile]), np.column_stack([along / tile, hi / tile])], axis=1)
    soup.grid(pos, np.stack([out, out], axis=1), uv)


def _flat(soup: _Soup, frame: LocalFrame, a: np.ndarray, b: np.ndarray, ha: np.ndarray, hb: np.ndarray,
          up: float, tile: float = 2.0) -> None:
    """A strip between two lines `a` and `b` (n, 2) at heights ha and hb, facing up (`up` 1) or down (-1)."""
    pos = np.stack([frame.to_ac(a[:, 0], a[:, 1], ha), frame.to_ac(b[:, 0], b[:, 1], hb)], axis=1)
    out = np.zeros_like(pos)
    out[..., 1] = up
    soup.grid(pos, out, pos[..., [0, 2]] / tile)  # AC x and z: small numbers, unlike eastings


def _box(soup: _Soup, frame: LocalFrame, centre: np.ndarray, u: np.ndarray, size: tuple[float, float],
         lo: float, hi: float) -> None:
    """A box standing from `lo` to `hi`, `size` (along u, across) in plan, with its four sides and its top."""
    v = np.array([-u[1], u[0]])
    a, b = size[0] / 2, size[1] / 2
    corners = np.array([centre - u * a - v * b, centre + u * a - v * b, centre + u * a + v * b, centre - u * a + v * b])
    for i in range(4):
        p, q = corners[i], corners[(i + 1) % 4]
        d = q - p
        out = np.array([d[1], -d[0]])  # the corners run anticlockwise: the outside is to the right
        _wall(soup, frame, np.array([p, q]), np.array([lo, lo]), np.array([hi, hi]), np.array([out, out]), 1.0)
    _flat(soup, frame, corners[[0, 1]], corners[[3, 2]], np.array([hi, hi]), np.array([hi, hi]), 1.0, 1.0)


def _prism(soup: _Soup, frame: LocalFrame, centre: np.ndarray, radius: float, lo: float, hi: float) -> None:
    theta = np.arange(PIER_SIDES + 1) * 2 * np.pi / PIER_SIDES
    ring = np.column_stack([np.cos(theta), np.sin(theta)])
    xy = centre + radius * ring
    pos = np.stack([frame.to_ac(xy[:, 0], xy[:, 1], np.full(len(xy), lo)),
                    frame.to_ac(xy[:, 0], xy[:, 1], np.full(len(xy), hi))], axis=1)
    out = _ac_dir(ring[:, 0], ring[:, 1], np.zeros(len(ring)))
    uv = np.stack([np.column_stack([theta / np.pi, np.full(len(xy), lo / 2)]),
                   np.column_stack([theta / np.pi, np.full(len(xy), hi / 2)])], axis=1)
    soup.grid(pos, np.stack([out, out], axis=1), uv)


def deck_meshes(d: dict, frame: LocalFrame, ground_sample) -> tuple[list[Mesh], dict]:
    """One deck's meshes: its road (the road's material), its concrete (footways, barriers, fascias, ends,
    abutments, piers), its underside, its steel rail (all visual, `BRIDGE_X<k>_*`), and the invisible colliders on
    its piers and abutments (`1WALL_PIER_X<k>`, `1WALL_ABUT_X<k>`). `ground_sample` gives the ground the walls and
    piers stand on (the terrain's, held under the deck: `GroundUnderDecks`)."""
    k = d["id"]
    xy = np.asarray(d["rows"]["xy"], float)
    ss = np.asarray(d["rows"]["s"], float)
    top = np.asarray(d["rows"]["z"], float)
    hd = np.asarray(d["rows"]["heading"], float)
    nrm = cl.normals(hd)
    tang = np.column_stack([np.cos(hd), np.sin(hd)])
    w = float(d["width_m"]) / 2
    half = float(d["deck_half_m"])
    inner = w + KERB_M
    crown = float(d["crown"])
    edge = top - crown * w
    under = top - float(d["depth_m"])
    road, concrete, soffit, rail = _Soup(), _Soup(), _Soup(), _Soup()
    piers_c, abut_c = _Soup(), _Soup()

    def at(o):
        return xy + nrm * o

    # The road: five points across, with its crown, as a ribbon's.
    offs = np.array([w, w / 2, 0.0, -w / 2, -w])
    pts = xy[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    hts = top[:, None] - crown * np.abs(offs)[None, :]
    pos = frame.to_ac(pts[..., 0], pts[..., 1], hts)
    up = np.zeros_like(pos)
    up[..., 1] = 1.0
    tile = sec.tile_m(d["surface"], textures.ROAD_TILE_M, textures.GRAVEL_TILE_M)
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, 5)[None, :], (ss / tile)[:, None]), axis=-1)
    road.grid(pos, up, uv)
    for sign in (1.0, -1.0):
        out = nrm * sign
        # The footway, flush with the road's edge; the barrier's inner face, its top and its outer face, which runs
        # on down as the deck's fascia to its underside.
        _flat(concrete, frame, at(sign * w), at(sign * inner), edge, edge, 1.0)
        _wall(concrete, frame, at(sign * inner), edge, edge + PARAPET_H, -out)
        _flat(concrete, frame, at(sign * inner), at(sign * half), edge + PARAPET_H, edge + PARAPET_H, 1.0)
        _wall(concrete, frame, at(sign * half), under, edge + PARAPET_H, out)
        # The steel rail on posts, centred on the barrier's top.
        mid = sign * (inner + half) / 2
        r_lo, r_hi = edge + RAIL_TOP - RAIL_SIZE, edge + RAIL_TOP
        for o, face in ((mid + RAIL_SIZE / 2, 1.0), (mid - RAIL_SIZE / 2, -1.0)):
            _wall(rail, frame, at(o), r_lo, r_hi, nrm * face)
        _flat(rail, frame, at(mid - RAIL_SIZE / 2), at(mid + RAIL_SIZE / 2), r_hi, r_hi, 1.0)
        _flat(rail, frame, at(mid - RAIL_SIZE / 2), at(mid + RAIL_SIZE / 2), r_lo, r_lo, -1.0)
        for s_post in np.arange(ss[0] + RAIL_POST_M / 2, ss[-1], RAIL_POST_M):
            p = np.array([np.interp(s_post, ss, at(mid)[:, 0]), np.interp(s_post, ss, at(mid)[:, 1])])
            u = np.array([np.interp(s_post, ss, tang[:, 0]), np.interp(s_post, ss, tang[:, 1])])
            base = float(np.interp(s_post, ss, edge)) + PARAPET_H
            _box(rail, frame, p, u / max(np.hypot(*u), 1e-9), (POST_SIZE, POST_SIZE), base, base + RAIL_TOP - PARAPET_H)
    # The underside, flat across, and the deck's two ends, closed from its underside to its top.
    _flat(soffit, frame, at(half), at(-half), under, under, -1.0)
    for row, face in ((0, -1.0), (len(ss) - 1, 1.0)):
        across = np.array([half, inner, w, w / 2, 0.0, -w / 2, -w, -inner, -half])
        p = xy[row] + np.outer(across, nrm[row])
        hi = np.array([edge[row]] * 3 + [top[row] - crown * w / 2, top[row], top[row] - crown * w / 2]
                      + [edge[row]] * 3)
        lo = np.full(len(across), under[row])
        _wall(concrete, frame, p, lo, hi, np.tile(tang[row] * face, (len(across), 1)))
        for sign in (1.0, -1.0):
            q = xy[row] + np.outer(np.array([sign * half, sign * inner]), nrm[row])
            _wall(concrete, frame, q, np.full(2, edge[row]), np.full(2, edge[row] + PARAPET_H),
                  np.tile(tang[row] * face, (2, 1)))
    # The abutments: a wall across the deck at each face, from its underside down into the ground, facing the
    # route; and wing walls along its edges from the face to the bridge's end.
    for ab in d["abutments"]:
        fr, er = int(ab["face_row"]), int(ab["end_row"])
        face = 1.0 if er < fr else -1.0  # towards the route: away from the bridge's end
        if fr == er and fr in (0, len(ss) - 1):
            face = 1.0 if fr == 0 else -1.0
        across = np.linspace(half, -half, max(int(math.ceil(2 * half)), 2) + 1)
        p = xy[fr] + np.outer(across, nrm[fr])
        g = ground_sample(p[:, 0], p[:, 1])
        g = np.where(np.isfinite(g), g, under[fr])
        lo = np.minimum(g, under[fr]) - WALL_EMBED_M
        hi = np.full(len(across), under[fr])
        # At the bridge's very end the deck's own end face closes it, over the road beyond.
        if fr != er and (hi - lo > WALL_EMBED_M + 0.05).any():
            outward = np.tile(tang[fr] * face, (len(across), 1))
            _wall(concrete, frame, p, lo, hi, outward)
            _wall(abut_c, frame, p, lo, hi, outward)
        lo_r, hi_r = sorted((fr, er))
        if hi_r > lo_r:
            sl = slice(lo_r, hi_r + 1)
            for sign in (1.0, -1.0):
                q = at(sign * half)[sl]
                g = ground_sample(q[:, 0], q[:, 1])
                g = np.where(np.isfinite(g), g, under[sl])
                lo = np.minimum(g, under[sl]) - WALL_EMBED_M
                if (under[sl] - lo > WALL_EMBED_M + 0.05).any():
                    _wall(concrete, frame, q, lo, under[sl], nrm[sl] * sign)
                    _wall(abut_c, frame, q, lo, under[sl], nrm[sl] * sign)
    # The piers: round columns from the ground to a headstock under the deck.
    for pier in d["piers"]:
        r = int(pier["row"])
        cols = np.asarray(pier["columns"], float)
        g = ground_sample(cols[:, 0], cols[:, 1])
        g = np.where(np.isfinite(g), g, under[r] - 6.0)
        beam_lo = under[r] - HEADSTOCK[1]
        for c_xy, gh in zip(cols, g):
            _prism(concrete, frame, c_xy, PIER_R, float(gh) - PIER_EMBED_M, beam_lo)
            # No higher than the column: under a low deck, the headstock starts lower than 3 m up.
            _prism(piers_c, frame, c_xy, PIER_R, float(gh) + PIER_COLLIDER[0],
                   min(float(gh) + PIER_COLLIDER[1], float(beam_lo)))
        _box(concrete, frame, xy[r], tang[r], (HEADSTOCK[0], 2 * half - 0.4), beam_lo, under[r])
    out = (road.meshes(f"{DECK_MESH}{k}_ROAD", d["style"]) + concrete.meshes(f"{DECK_MESH}{k}_CONCRETE", CONCRETE)
           + soffit.meshes(f"{DECK_MESH}{k}_SOFFIT", SOFFIT) + rail.meshes(f"{DECK_MESH}{k}_RAIL", RAIL_MATERIAL)
           + piers_c.meshes(f"{PIER_MESH}_X{k}", RAIL_MATERIAL, renderable=False)
           + abut_c.meshes(f"{ABUTMENT_MESH}_X{k}", RAIL_MATERIAL, renderable=False))
    stats = {"meshes": len(out), "vertices": int(sum(len(m.positions) for m in out)), "piers": len(d["piers"])}
    return out, stats


def decks(doc: dict | None, frame: LocalFrame, ground_sample, built=None) -> tuple[list[Mesh], dict]:
    """Every deck's meshes (`deck_meshes`), and their numbers. `built(e, n)`: the ground as built, NaN where there's none.
    Beside the route its verge and skirt lie lower than the DEM, and an abutment's corner there hung in the air."""
    if not doc or not doc["decks"]:
        return [], {"decks": 0}
    dem_sample = ground_sample
    if built is not None:
        def ground_sample(e, n):
            return np.fmin(dem_sample(e, n), built(e, n))
    meshes, verts, piers = [], 0, 0
    for d in doc["decks"]:
        ms, st = deck_meshes(d, frame, ground_sample)
        meshes += ms
        verts += st["vertices"]
        piers += st["piers"]
    return meshes, {"decks": len(doc["decks"]), "meshes": len(meshes), "vertices": verts, "piers": piers}
