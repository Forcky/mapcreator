"""Static checks on a finished track folder: everything we can verify without the game.

Each rule comes from a known cause of load failures or crashes (see
docs/ac-format.md). The in-game checks (does it load, are the wheels on the
ground, does the AI finish) live in the Windows test harness.

Two kinds of failure:
- **Build failures** (`Report.failed`): a malformed KN5, a missing dummy, a
  broken AI file. They're our pipeline's fault, and the person who drew the
  road can't do anything about them.
- **Route failures** (`Report.route_failed`): a bend tighter than any real
  road (`MIN_RADIUS_M`). Usually the route turns back on itself at a junction,
  or a waypoint sits just off the road, and moving a waypoint fixes it. A road
  that really is that tight can be built anyway (`allow_tight_bends`), down to
  `FLOOR_RADIUS_M`; the bend is then a warning.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from scipy.interpolate import CubicSpline
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import ai_line, damp, kerbs, kn5, pit_boxes, racing_line, spectators, stage_boards
from mapcreator.core.crossing_roads import ABUTMENT_MESH, CLEARANCE_M, DECK_DEPTH_M, DECK_MESH, PIER_MESH
from mapcreator.core.package import ROAD_KEYS, SURFACE_KEYS, surface_keys
from mapcreator.core.landmarks import COLLIDER as LANDMARK_COLLIDER
from mapcreator.core.landmarks import ROTOR
from mapcreator.core.layout import SPAWN_WHEEL_ACROSS_M, SPAWN_WHEEL_ALONG_M
from mapcreator.core.power import POWER_COLLIDER
from mapcreator.core.scenery import TRUNK_MESH

REQUIRED_DUMMIES = {"AC_PIT_0", "AC_START_0", "AC_HOTLAP_START_0"}
AB_GATES = ("AC_AB_START", "AC_AB_FINISH")
LAP_GATES = ("AC_TIME_0", "AC_TIME_1", "AC_TIME_2")  # a circuit's: the start/finish line and two sector gates
KNOWN_DUMMY = re.compile(r"^AC_(PIT_\d+|START_\d+|HOTLAP_START_\d+|AB_(START|FINISH)_[LR]|TIME_\d+_[LR])$")
SPAWN = re.compile(r"^AC_(PIT|START|HOTLAP_START)_\d+$")
GRID_CLEARANCE_M = 3.5  # grid spots closer than this would put two cars in one place (a pair stands 4 m apart)
TRUNK_SPAWN_CLEARANCE_M = 3.0  # a tree or pole collider nearer a spawn than this could be inside or touching the car
SCENERY_COLLIDERS = (("tree", TRUNK_MESH), ("power", POWER_COLLIDER),  # invisible walls the scenery stage adds
                     ("pier", PIER_MESH), ("abutment", ABUTMENT_MESH),  # and a bridge over the route's (mesh stage)
                     ("footbridge stair", "1WALL_STAIRS_"),
                     ("signal post", "1WALL_SIGNAL_"),  # and the traffic signals' (`core.signals`)
                     ("regulatory sign post", "1WALL_SIGN_"),  # and the regulatory signs' (`core.signs`)
                     ("parking sign post", "1WALL_PARKING_"),  # and the parking signs' (`core.parking`)
                     ("bus stop post and shelter", "1WALL_BUSSTOP_"),  # and the bus stops' (`core.bus_stops`)
                     ("street light column", "1WALL_STREETLIGHT_"),  # and the street lights' (`core.street_lights`)
                     ("gate post", "1WALL_GATE_"),  # and the gates' and cattle grids' posts (`core.gates`)
                     ("silo, tank and tower", LANDMARK_COLLIDER),  # and the landmarks' (`core.landmarks`)
                     ("barrier", "1WALL_BARRIER_"), ("marshal hut", "1WALL_MARSHAL_"))  # a race track's (`core.race`)
# Structures over the route, visual only (`core.rail_and_paths`): their decks clear the road under them by this.
OVERHEAD_DECKS = ("FOOTBRIDGE_", "RAILBRIDGE_")
OVERHEAD_CLEARANCE_M = 4.6
OVERHEAD_TOLERANCE_M = 0.01  # float32 vertices
SPAWN_HEIGHT = (0.15, 0.8)  # over the road under its middle: the most is on a steep road (`layout.SPAWN_WHEEL_CLEAR_M`)
SPAWN_WHEEL_HEIGHT = (0.0, 0.5)  # and over the road under the lowest of a car's wheels
AI_HEIGHT = (0.3, 0.5)
# A gate must reach past both road edges; any span is fine as long as it does. This floor only catches
# a degenerate gate (both ends in one place).
MIN_GATE_M = 3.0
# The length as `package.ui_track_json` writes it: kilometres to two places, then the unit. Content Manager ignores
# a bare number, so the unit has to be there.
UI_LENGTH = re.compile(r"^\d+\.\d{2} km$")
MIN_RADIUS_M = 5.0  # tighter than any real hairpin: usually a routing artefact
# Not even on request below this: the route turns on the spot. It also keeps the AI line's slowest speed,
# sqrt(MU * G * r), above the 5 m/s the speed check wants.
FLOOR_RADIUS_M = 2.5
MIN_AI_SPEED = 5.0


@dataclass(frozen=True)
class StubCheck:
    """A side road's stub (`core.stubs`), as the checks see it, in AC x/z."""
    paved: shapely.Geometry  # its throat and carriageway
    centre: np.ndarray  # (n, 2) points along its centreline, from just past the mainline's edge to its end
    seams: np.ndarray  # (n, 2, 2) pairs of points either side of where its road meets the mainline's and its own


@dataclass(frozen=True)
class JunctionCheck:
    """A side road's junction (`core.junctions`), as the checks see it, in AC x/z."""
    label: str  # how the report names it
    mouth: shapely.Geometry  # its carriageway beside the road, out to MOUTH_BAND_M beyond the edge
    road: shapely.Geometry  # its carriageway out to its end (100 m)
    stub: StubCheck | None = None  # its stub, if it has one


@dataclass(frozen=True)
class CrossingCheck:
    """The roads crossing the route drawn (`core.crossing_roads`), as the checks see them, in AC x/z: each piece of
    road, checked as a stub's ribbon is (drawn, no hole round it, no ground over it), and how many decks."""
    roads: tuple  # ((label, StubCheck), ...)
    decks: int = 0


@dataclass(frozen=True)
class RoundaboutCheck:
    """A roundabout the route drives (`core.roundabouts`), as the checks see it, in AC x/z: its two ends, each checked
    as a stub on the road; its ring, drawn along its centreline; and its island, with no hole in it."""
    label: str
    parts: tuple  # ((part, StubCheck), ...): "leaving", "joining", "ring", "island"
    road: shapely.Geometry | None = None  # its ring's paved outline and its exits' stubs: nothing stands on them
    bare: shapely.Geometry | None = None  # its island, or a big island's edge: no tree or pole collider stands there


@dataclass(frozen=True)
class BridgeCheck:
    """One of the route's own bridges (`core.bridges`), as the checks see it, in AC axes."""
    label: str
    parapets: tuple  # ((side, (n, 2) x/z points along the parapet's face, one a row), ...)
    deck: shapely.Geometry | None = None  # an open deck's plan, less its ends (x/z)
    underside: tuple[np.ndarray, np.ndarray] | None = None  # points along the open deck (x/z) and its underside's y


BRIDGE_COLLIDER = "1WALL_BRIDGE_"  # the parapets' colliders (`core.bridges.COLLIDER_PREFIX`)
BRIDGE_COLLIDER_GAP_M = 0.05  # every row of a parapet's face has a collider vertex this close
BRIDGE_GROUND_CLEAR_M = 0.45  # no ground nearer an open deck's underside than this (the ground is kept 0.5 m below)
BRIDGE_SAMPLE_M = 1.0
# What `bridge_failures` finds wrong with a bridge, and how the report says it.
BRIDGE_FAULTS = {"collider_gap": "a collider along each parapet's face with no gap",
                 "ground_above": f"no ground within {BRIDGE_GROUND_CLEAR_M:.2f} m of an open deck's underside"}

SEAM_STEP_M = 0.05  # where a stub's road meets the mainline's or its own, no step bigger than this
STUB_GROUND_CLEAR_M = 0.02  # no ground (verge, skirt or terrain) more than this above a stub's road
STUB_GROUND_REACH_M = 3.0  # the ground round a stub, its verges and a metre more, must have no hole
STUB_SAMPLE_M = 1.0
# What must stand clear of side roads, and where: (what, mesh name prefixes, the JunctionCheck area).
JUNCTION_CLEAR = (("guard rails", ("RAIL_", "1WALL_RAIL_"), "mouth"),
                  ("guide posts and signs", ("FURNITURE_",), "mouth"),
                  ("tree colliders", (TRUNK_MESH,), "road"),
                  ("power colliders", (POWER_COLLIDER,), "road"),
                  ("silo, tank and tower colliders", (LANDMARK_COLLIDER,), "road"),
                  # The traffic signals' and blades' posts stand at the corners, clear of the mouths; their lanterns
                  # and mast arms reach over the road, as the real ones do, so only the posts' colliders are checked.
                  ("signal post colliders", ("1WALL_SIGNAL_",), "mouth"),
                  # The regulatory signs' posts: on the verge clear of the mouths, or beside a side road outside its
                  # carriageway and stub (`core.signs`).
                  ("regulatory sign post colliders", ("1WALL_SIGN_",), "mouth"),
                  # The parking signs' posts: on the footpath, kept off the same mouths (`core.parking`).
                  ("parking sign post colliders", ("1WALL_PARKING_",), "mouth"),
                  ("bus stop colliders", ("1WALL_BUSSTOP_",), "mouth"),
                  # The street lights' columns, kept off the same mouths (`core.street_lights`); their arms reach over
                  # the road.
                  ("street light column colliders", ("1WALL_STREETLIGHT_",), "mouth"),
                  # The mapped fences and walls, cut where a side road opens (`core.mapped_fences`).
                  ("fences", ("FENCING_", "1WALL_FENCE_"), "mouth"))


# The closures on the stubs (`core.stub_closures`): their visual meshes, and their colliders, which are solid (WALL).
CLOSURE_MESHES = ("CLOSURE_", "POLICE_")
CLOSURE_COLLIDERS = (("closure", "1WALL_CLOSURE_"), ("police car", "1WALL_POLICE"))
SOLID_ROAD_CLEARANCE_M = 5.0  # no solid closure or car nearer the road's edge than this (the research's Q9)
SOLID_SPAWN_CLEARANCE_M = 3.0  # nor nearer a spawn than this
CLOSURE_ON_STUB_M = 3.5  # every closure or car vertex within this of a stub's paved outline (stakes, a car's verge)
# The rally stage boards at the gates (`core.stage_boards`): their meshes, and how far from a gate's middle a board
# standing for it may be (moved off a mouth by up to SHIFT_MAX_M, and beside a wide road).
STAGE_BOARD_MESHES = stage_boards.MESH_PREFIX + "_"
STAGE_BOARD_GATE_REACH_M = stage_boards.SHIFT_MAX_M + 10.0
SPECTATOR_CLEAR_M = 4.0  # `spectators` keeps SURFACE_CLEAR_M; a stake's and a hand's width of slack


@dataclass(frozen=True)
class TightBend:
    """The tightest point of a layout's AI line, where that's under MIN_RADIUS_M."""
    layout: str
    radius_m: float
    x: float  # AC coordinates
    z: float


@dataclass
class Report:
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)  # build failures: ours
    route_failed: list[str] = field(default_factory=list)  # about the drawn road: fixable, or can be accepted
    warnings: list[str] = field(default_factory=list)
    bends: list[TightBend] = field(default_factory=list)

    def check(self, ok: bool, what: str) -> bool:
        (self.passed if ok else self.failed).append(what)
        return ok

    @property
    def ok(self) -> bool:
        return not self.failed and not self.route_failed


def bend_checks(rep: Report, label: str, line: ai_line.AiLine, *, allow_tight_bends: bool = False,
                radius: np.ndarray | None = None, at: np.ndarray | None = None) -> None:
    """The AI line's speeds and the road's tightest bend: `radius` at AC x/z points `at`, by default the AI line's
    own radius at its points. A slow AI line is put down to the bend when there's one."""
    radius = line.extra[:, 4] if radius is None else np.asarray(radius, dtype=float)
    at = np.asarray(line.pos, dtype=float)[:, [0, 2]] if at is None else np.asarray(at, dtype=float)
    i = int(np.argmin(radius))
    r = float(radius[i])
    v = line.extra[:, 0]
    rep.check(bool(np.isfinite(v).all() and (v.min() > MIN_AI_SPEED or r < MIN_RADIUS_M)),
              f"{label}: AI speeds finite and above 18 km/h")
    what = f"{label}: tightest bend radius {r:.1f} m (needs >= {MIN_RADIUS_M:.0f} m)"
    if r >= MIN_RADIUS_M:
        rep.check(True, what)
        return
    rep.bends.append(TightBend(label, r, float(at[i][0]), float(at[i][1])))
    if allow_tight_bends and r >= FLOOR_RADIUS_M:
        rep.warnings.append(f"{what}; built anyway, as asked")
    else:
        rep.route_failed.append(what)


# The racing line (core/racing_line.py) keeps at least EDGE_MARGIN_M from each road edge; between its stations, at
# the apex of a hairpin, it can come a few centimetres closer. This much closer fails.
AI_EDGE_MIN_M = racing_line.EDGE_MARGIN_M - 0.2
# Where it's fast it keeps more (racing_line.edge_margin, #50), or the middle of a road too narrow for that. This
# much less than that is a warning: the build goes on, as with the line's radius below.
AI_EDGE_SPEED_TOL_M = 0.2
# The line may be this much (a share) tighter than the road nearby before it's warned about. Only a warning, by
# the maintainer's decision (#44): it never stops a build.
LINE_RADIUS_TOL = 0.05
LINE_RADIUS_NEAR_M = 30.0  # either side of a point, the road's tightest radius in this reach is "nearby"
# Above this radius the planned speed is capped anyway, so the line's radius there doesn't matter.
LINE_RADIUS_CARE_M = ai_line.V_MAX ** 2 / (ai_line.MU * ai_line.G)


def _spacing(line: ai_line.AiLine) -> float:
    return float(np.median(np.diff(line.length))) if len(line.length) > 1 else 1.0


def _radius(xz: np.ndarray) -> np.ndarray:
    """Radius at each point of a line of AC x/z points (1 m apart, or 5 m as written now): traced through a spline
    every metre, smoothed as the AI file's own, the tightest within half a spacing of each point."""
    xz = np.asarray(xz, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
    if len(s) < 4 or s[-1] <= 0:
        return np.full(len(s), 1000.0)
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    spline = CubicSpline(s[keep], xz[keep])
    fine = np.append(np.arange(0.0, s[-1], 1.0), s[-1])
    d1, d2 = spline(fine, 1), spline(fine, 2)
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(d1[:, 0], d1[:, 1]) ** 3, 1e-12)
    r = ai_line.radius_of(k, 1.0)
    owner = np.searchsorted((s[1:] + s[:-1]) / 2, fine)  # the nearest point to each metre
    out = np.full(len(s), np.inf)
    np.minimum.at(out, owner, r)
    empty = ~np.isfinite(out)  # points under a metre apart
    out[empty] = np.interp(s[empty], fine, r)
    return out


def road_middle(line: ai_line.AiLine) -> tuple[np.ndarray, np.ndarray]:
    """The middle of the road beside each AI point, from the point and its distances to the two edges (fields 5
    and 6), as AC x/z; and its radius. On a line along the middle of the road, the line itself. From points 5 m
    apart the radius reads a little tight in hairpins (Brinktop Road's 7.2 m corner as 6.9 m), so the route check
    reads the centreline itself when it has it (`track_folder`'s `road_radius`)."""
    fwd = line.extra[:, [13, 15]]
    left = np.column_stack([fwd[:, 1], -fwd[:, 0]]) / np.maximum(np.hypot(*fwd.T), 1e-9)[:, None]
    xz = np.asarray(line.pos, dtype=float)[:, [0, 2]] + left * ((line.extra[:, 5] - line.extra[:, 6]) / 2)[:, None]
    return xz, _radius(xz)


def racing_line_checks(rep: Report, label: str, line: ai_line.AiLine, road: RoadSurface, middle_radius) -> None:
    """The AI line stays on the road, AI_EDGE_MIN_M or more from each edge (by its own edge distances, and on the
    road's triangles): failures. It keeps the margin its planned speed asks for, and nowhere bends tighter than
    the road does nearby: warnings if not."""
    side = np.minimum(line.extra[:, 5], line.extra[:, 6])
    i = int(np.argmin(side))
    rep.check(bool(side[i] >= AI_EDGE_MIN_M),
              f"{label}: AI line at least {AI_EDGE_MIN_M:.1f} m inside both road edges "
              f"({side[i]:.2f} m at the closest, {line.length[i]:.0f} m along it)")
    # The margin for the planned speed, or half the road where it's narrower than twice that.
    need = np.minimum(racing_line.edge_margin(line.extra[:, 0]), (line.extra[:, 5] + line.extra[:, 6]) / 2)
    short = need - side
    j = int(np.argmax(short))
    what = (f"{side[j]:.2f} m from the edge at {line.extra[j, 0] * 3.6:.0f} km/h, {line.length[j]:.0f} m along it, "
            f"against {need[j]:.2f} m")
    if short[j] <= AI_EDGE_SPEED_TOL_M:
        rep.passed.append(f"{label}: AI line keeps its speed's margin from both road edges "
                          f"({racing_line.EDGE_MARGIN_M:.1f} m at {racing_line.MARGIN_SLOW_KMH:.0f} km/h to "
                          f"{racing_line.EDGE_MARGIN_FAST_M:.1f} m at {racing_line.MARGIN_FAST_KMH:.0f} km/h; "
                          f"the closest {what})")
    else:
        rep.warnings.append(f"{label}: the AI line runs close to the edge for its speed: {what}")
    spacing = _spacing(line)
    pick = np.arange(0, len(line.pos), max(int(round(5.0 / spacing)), 1))  # every point, or every 5 m
    fwd = line.extra[pick][:, [13, 15]]
    left = np.column_stack([fwd[:, 1], -fwd[:, 0]]) / np.maximum(np.hypot(*fwd.T), 1e-9)[:, None]
    xz = np.asarray(line.pos, dtype=float)[pick][:, [0, 2]]
    off = ~(road.covers(xz + left * AI_EDGE_MIN_M) & road.covers(xz - left * AI_EDGE_MIN_M))
    short = (f" ({int(off.sum())} of {len(pick)} points short, the first {line.length[pick][off][0]:.0f} m along it)"
             if off.any() else "")
    rep.check(not bool(off.any()),
              f"{label}: the road's triangles reach {AI_EDGE_MIN_M:.1f} m either side of the AI line{short}")
    r_line = _radius(np.asarray(line.pos, dtype=float)[:, [0, 2]])
    w = 2 * max(int(round(LINE_RADIUS_NEAR_M / spacing)), 1) + 1
    nearby = minimum_filter1d(np.asarray(middle_radius, dtype=float), w, mode="nearest")
    ratio = np.where(r_line < LINE_RADIUS_CARE_M, r_line / np.minimum(nearby, LINE_RADIUS_CARE_M), np.inf)
    j = int(np.argmin(ratio))
    if ratio[j] >= 1 - LINE_RADIUS_TOL:
        rep.passed.append(f"{label}: AI line's tightest radius {r_line.min():.1f} m, nowhere tighter than the road "
                          f"nearby (worst {r_line[j]:.1f} m against {nearby[j]:.1f} m, "
                          f"{line.length[j]:.0f} m along it)")
    else:
        rep.warnings.append(f"{label}: the AI line bends tighter than the road near {line.length[j]:.0f} m along it: "
                            f"{r_line[j]:.1f} m against the road's {nearby[j]:.1f} m")


# Kerbed town roads (`core.kerbs`): the hidden ramps (`kerbs.is_ramp`) under the drawn kerbs, the footpaths.
KERB_JOIN_M = 0.002  # every ramp vertex is another ground mesh's vertex, within this (float32 vertices)
# The AI line keeps its margin from the kerb face plus kerbs.AI_EXTRA_M (Q11), so from the ramp's foot (the channel's
# lip, CHANNEL_M inside the face) at least this; 0.2 m less fails, as for the road's edges (AI_EDGE_MIN_M).
AI_KERB_MIN_M = racing_line.EDGE_MARGIN_M + kerbs.AI_EXTRA_M - kerbs.CHANNEL_M - 0.2
SPAWN_KERB_MIN_M = 0.5  # every spawn at least this clear of a kerb's ramp, between the kerbs
# What stands on a footpath and must keep off the ramp: tree trunks', signal posts' and signs' colliders.
KERB_COLLIDERS = (TRUNK_MESH, "1WALL_SIGNAL_", "1WALL_SIGN_", "1WALL_PARKING_", "1WALL_BUSSTOP_",
                  "1WALL_STREETLIGHT_", "1WALL_FENCE_")


def kerb_checks(rep: Report, label: str, data: dict, dummies: dict, line: ai_line.AiLine) -> None:
    """On a track with kerbed town roads: every kerb's hidden ramp joins the road and the footpath with no gap (each of
    its vertices is another ground mesh's), no tree, post or sign collider stands over a ramp, every spawn is on the
    road between the kerbs, and the AI line keeps clear of every kerb face (failures). Nothing to check without."""
    meshes = [n for n in data["nodes"] if n["class"] == 2]
    ramps = [n for n in meshes if kerbs.is_ramp(n["name"])]
    if not ramps:
        return
    rep.check(all(n["renderable"] == 0 for n in ramps), f"{label}: {len(ramps)} kerb ramp meshes, all invisible")
    others = [n["vertices"]["pos"].astype(float) for n in meshes
              if is_ground_mesh(n["name"]) and not kerbs.is_ramp(n["name"])]
    rp = np.unique(np.concatenate([n["vertices"]["pos"].astype(float) for n in ramps]).round(4), axis=0)
    gap = cKDTree(np.concatenate(others)).query(rp, workers=cpus.count())[0] if others else np.full(len(rp), np.inf)
    loose = int((gap > KERB_JOIN_M).sum())
    rep.check(loose == 0, f"{label}: every kerb ramp joins the road and the footpath with no gap"
              + (f" ({loose} of {len(rp)} vertices loose, the worst {gap.max():.3f} m off)" if loose else ""))
    # The pram ramps' surfaces (`kerbs.is_pram`) are road a car drives, as the hidden ramps are: nothing stands on them.
    prams = [n for n in meshes if kerbs.is_pram(n["name"])]
    tri = np.concatenate([n["vertices"]["pos"].astype(float)[n["indices"].reshape(-1, 3)] for n in ramps + prams])
    plan = shapely.union_all(shapely.polygons(tri[:, :, [0, 2]]).tolist())
    shapely.prepare(plan)
    on = []
    for prefix in KERB_COLLIDERS:
        found = [n for n in meshes if n["name"].startswith(prefix)]
        if found:
            xz = np.concatenate([n["vertices"]["pos"][:, [0, 2]].astype(float) for n in found])
            if shapely.contains_xy(plan, xz[:, 0], xz[:, 1]).any():
                on.append(prefix.rstrip("_"))
    rep.check(not on, f"{label}: no tree, post or sign collider stands on a kerb's ramp" + (f" ({on})" if on else ""))
    # A circuit's pit boxes stand off the road (`core.pit_boxes`, `pit_checks`).
    spawns = np.array([d["matrix"][3, [0, 2]] for n, d in dummies.items() if SPAWN.match(n)
                       and not (is_circuit(dummies) and n.startswith("AC_PIT_"))]).reshape(-1, 2)
    if len(spawns):
        near = float(shapely.distance(plan, shapely.points(spawns)).min())
        rep.check(near >= SPAWN_KERB_MIN_M, f"{label}: every spawn on the road between the kerbs, at least "
                  f"{SPAWN_KERB_MIN_M:.1f} m from a kerb ({near:.2f} m)")
    pts = np.asarray(line.pos, float)[:, [0, 2]]
    dist = shapely.distance(plan, shapely.points(pts))
    i = int(np.argmin(dist))
    rep.check(bool(dist[i] >= AI_KERB_MIN_M), f"{label}: AI line clear of every kerb face, at least "
              f"{AI_KERB_MIN_M + kerbs.CHANNEL_M:.2f} m from it ({dist[i] + kerbs.CHANNEL_M:.2f} m at the closest, "
              f"{line.length[i]:.0f} m along it)")


VERTICAL_G_LIMIT = 0.5  # a crest or sag pulling more than this, at the AI's planned speed, gets a warning
VERTICAL_EDGE_M = 20  # metres at each end of the AI line left out of that check


def vertical_checks(rep: Report, label: str, line: ai_line.AiLine) -> None:
    """A warning, never a failure, where a crest or sag is tighter than the AI's planned speed suits: more than
    VERTICAL_G_LIMIT of extra vertical acceleration. Real narrow hill roads have such crests, so the profile
    isn't smoothed to suit; but a tight one can also mean the line reads a cutting beside the road."""
    s = np.asarray(line.length, dtype=float)
    if len(s) < 50:
        return
    grid = np.arange(s[0], s[-1], 1.0)
    h = uniform_filter1d(np.interp(grid, s, np.asarray(line.pos, dtype=float)[:, 1]), 10, mode="nearest")
    k = uniform_filter1d(np.gradient(np.gradient(h)), 10, mode="nearest")  # 1/m: + is a sag, - a crest
    v = np.interp(grid, s, line.extra[:, 0])
    extra = v ** 2 * np.abs(k) / 9.81
    extra[:VERTICAL_EDGE_M] = extra[-VERTICAL_EDGE_M:] = 0.0  # the derivatives aren't reliable at the line's ends
    i = int(np.argmax(extra))
    if extra[i] > VERTICAL_G_LIMIT:
        rep.warnings.append(
            f"{label}: a {'sag' if k[i] > 0 else 'crest'} at {grid[i]:.0f} m along the AI line has a "
            f"{1 / abs(k[i]):.0f} m vertical radius: {extra[i]:.2f} g extra at the AI's planned {v[i] * 3.6:.0f} km/h")


def bend_hint_checks(rep: Report, label: str, line: ai_line.AiLine, road: RoadSurface, hints_ini: Path, *,
                     circuit: bool = False) -> None:
    """A warning, never a failure, at each bend AC's AI would take faster than the road allows: over a crest, down
    a steep grade, with no banking, braking for it over a crest or while turning, or thrown wide by a crest
    (`ai_line.bend_hints`, #63). It says where the bend is, the speeds, and what hint `data/ai_hints.ini` holds there.
    The bends are found from the AI file, as the track stage found them, with the banking read from the road's
    triangles (`_banking`). Only where
    the car is over the grip on a level road: elsewhere even 7% of banking away from the bend leaves the pace over
    0.96, nowhere near BEND_TRIGGER. And on the way into a bend the car has to brake for while it turns."""
    level = ai_line.bend_paces(line)
    short = np.interp(np.asarray(line.length, dtype=float), level["s"], level["pace"]) < 1.0
    short[1:] |= short[:-1].copy()
    short[:-1] |= short[1:].copy()
    # And on the way into each bend a car has to brake for while it turns, or that a crest throws it wide in: steep
    # banking there helps it.
    find, lap = ai_line.lap_bend_hints if circuit else ai_line.bend_hints, line.lap if circuit else 0.0
    along = np.asarray(line.length, dtype=float)
    for b in find(line):
        if b.turning or b.wide_m:
            for t in {-lap, 0.0, lap}:
                short |= (along + t >= b.start - BANKING_BEFORE_M) & (along + t <= b.end + ai_line.PROFILE_M)
    bends = find(line, _banking(line, road, short))
    if not bends:
        rep.passed.append(f"{label}: no bend the AI would take faster than the road allows")
        return
    written = _hint_ranges(hints_ini)
    s = np.asarray(line.length, dtype=float)
    total = max(line.lap if circuit else float(s[-1]), 1.0)
    turns = (-total, 0.0, total) if circuit else (0.0,)  # a bend across the start line has its hint in two pieces
    for b in bends:
        over = [v for s0, s1, v in written for t in turns if s0 * total + t < b.end and s1 * total + t > b.start]
        if over and min(over) <= b.pace + 1e-6:
            hint = f"a hint of {min(over):g} is written there"
        else:
            hint = f"no hint of {b.pace:g} is written there" + (f" (only {min(over):g})" if over else "")
        why = ([f"over a {b.crest_radius_m:.0f} m crest"] if np.isfinite(b.crest_radius_m) else []) + [
            f"{b.descent * 100:.1f}% downhill", f"{round(b.banking * 100, 1) + 0.0:.1f}% banking"]
        where = f"at {b.start:.0f}-{b.end:.0f} m along the AI line ({', '.join(why)})"
        if b.turning:
            rep.warnings.append(
                f"{label}: the {b.radius_m:.0f} m bend {where}: having to brake for it while it turns, the car may "
                f"do {b.ai_kmh:.0f} km/h at {b.at:.0f} m, where the grip left allows {b.road_kmh:.0f} km/h; {hint}")
            continue
        if b.wide_m:
            rep.warnings.append(
                f"{label}: the {b.radius_m:.0f} m bend {where}: the crest at {b.at:.0f} m takes so much weight "
                f"off the tyres that the car may slide {b.wide_m:.1f} m wide at {b.ai_kmh:.0f} km/h, and should do "
                f"{b.road_kmh:.0f} km/h; {hint}")
            continue
        if b.car_kmh is not None and b.car_kmh > b.ai_kmh + 1.0:
            # Braking over a crest: the car is furthest over on the bend's way in, so the bend is named by its
            # tightest radius over the hint, where the hint holds the AI's corner speed lowest.
            tight = float(np.min(np.interp(np.arange(b.start, b.end + 0.5), s, line.extra[:, 4])))
            corner = np.sqrt(ai_line.BEND_GRIP * ai_line.G * tight) * 3.6
            rep.warnings.append(
                f"{label}: the {tight:.0f} m bend {where}: braking over the crest before it, the car may reach the "
                f"{b.radius_m:.0f} m radius on its way in at {b.car_kmh:.0f} km/h, where AC's AI plans "
                f"{b.ai_kmh:.0f} km/h and the grip left allows {b.road_kmh:.0f} km/h ({b.pace:g} of the "
                f"{corner:.0f} km/h the AI works out for its tightest radius); {hint}")
            continue
        corner = np.sqrt(ai_line.BEND_GRIP * ai_line.G * b.radius_m) * 3.6
        rep.warnings.append(
            f"{label}: the {b.radius_m:.0f} m bend {where}: AC's AI may take it at {b.ai_kmh:.0f} km/h where the "
            f"grip left allows {b.road_kmh:.0f} km/h ({b.pace:g} of the {corner:.0f} km/h it works out for the "
            f"radius); {hint}")


def exit_clearance_checks(rep: Report, label: str, line: ai_line.AiLine, hints_ini: Path) -> None:
    """A warning, never a failure, wherever the line apexes early (`ai_line.exit_stretches`) and leaves
    less than ai_line.EXIT_CLEARANCE_M from the outside edge for the AI's slide out of the bend: the track stage
    keeps that room, so a line written by it shows none unless the road was too narrow, and then it says what hint
    `data/ai_hints.ini` holds there. Found from the AI file every metre: its radius, turn, grade and side distances."""
    s0 = np.asarray(line.length, dtype=float)
    if len(s0) < 3:
        return
    s = np.append(np.arange(0.0, s0[-1], ai_line.PROFILE_M), s0[-1])

    def at(k):
        return np.interp(s, s0, line.extra[:, k])

    found = [x for x in ai_line.exit_stretches(s, np.maximum(at(4), 1.0), np.sign(at(8)), at(17), at(5), at(6))
             if x.room < ai_line.EXIT_CLEARANCE_M - ai_line.EXIT_SHORT_TOL_M]
    if not found:
        rep.passed.append(f"{label}: no early apex short of {ai_line.EXIT_CLEARANCE_M:g} m from the outside edge")
        return
    written = _hint_ranges(hints_ini)
    total = max(float(s0[-1]), 1.0)
    for x in found:
        over = [v for a, b, v in written if a * total < x.end and b * total > x.start]
        hint = f"a hint of {min(over):g} is written there" if over else "no hint is written there"
        rep.warnings.append(
            f"{label}: the line apexes early in the {x.radius_m:.0f} m bend at {x.start:.0f}-{x.end:.0f} m along it "
            f"and leaves {x.room:.1f} m from the outside edge, where the AI's slide out of it needs "
            f"{ai_line.EXIT_CLEARANCE_M:g} m; {hint}")


BANKING_INSET_M = 0.25  # the banking is read this far inside each road edge, to be sure of hitting the road
BANKING_BEFORE_M = 150.0  # and from this far before a bend the car has to brake for while it turns


def _banking(line: ai_line.AiLine, road: RoadSurface, where: np.ndarray) -> np.ndarray:
    """The road's banking beside each AI point, as its rise to the left per metre, from its triangles: straight
    across the road's middle (`road_middle`), from just inside its right edge to just inside its left, the same
    distance either side of the crown, so the crown cancels out as in `ai_line.road_banking`. Across the road, not
    the line: in a tight bend the line's heading is several degrees off the road's, and on a steep grade that tilt
    reads as banking. Only at the points `where` says: 0 elsewhere, and where the road isn't found."""
    out = np.zeros(len(line.pos))
    if len(line.pos) < 2:
        return out
    middle, _ = road_middle(line)
    along = np.gradient(middle, axis=0)
    left = np.column_stack([along[:, 1], -along[:, 0]]) / np.maximum(np.hypot(*along.T), 1e-9)[:, None]
    half = (line.extra[:, 5] + line.extra[:, 6]) / 2 - BANKING_INSET_M
    for i in np.flatnonzero(where & (half > 0)):
        top = float(line.pos[i, 1]) + 1.0  # the road under the line, not one under the route's bridge
        up = road.height(*(middle[i] + left[i] * half[i]), below=top)
        down = road.height(*(middle[i] - left[i] * half[i]), below=top)
        if up is not None and down is not None:
            out[i] = (up - down) / (2 * half[i])
    return out


def _hint_ranges(path: Path) -> list[tuple[float, float, float]]:
    """Each `[HINT_n]` in an ai_hints.ini as (START, END, VALUE); none if there's no file."""
    if not path.exists():
        return []
    out = []
    for block in re.split(r"^\[HINT_\d+\]\s*$", path.read_text(encoding="ascii"), flags=re.M)[1:]:
        values = dict(re.findall(r"^(START|END|VALUE)=([-+.\deE]+)\s*$", block, flags=re.M))
        if len(values) == 3:
            out.append((float(values["START"]), float(values["END"]), float(values["VALUE"])))
    return out


def is_road_mesh(name: str) -> bool:
    """A physics mesh of the drivable road: sealed (1ROAD_###) or unsealed (1GRAVEL_###)."""
    return name[:1].isdigit() and any(k in name for k in ROAD_KEYS)


# A point's road triangle is looked for among the 16 whose centroids are nearest it, then, where none of those holds
# it, among 256. A large triangle's centroid can be further from a point it holds than 16 smaller triangles' are: on a
# road one half of which is far wider than the other (a council's kerb found across a divided road's median), a point
# 1 m off the AI line, under a 5.5 m triangle of the wide half, read as off the road (28 Nov 2026).
NEAR_TRIANGLES = (16, 256)


class RoadSurface:
    """Height of the road (1ROAD and 1GRAVEL meshes) under arbitrary X/Z points. Where two road surfaces overlap in plan
    (a road drawn under the route's bridge, `core.crossing_roads`, and the deck, `core.bridges`), `height` takes the
    one closest below a given height, or the highest."""

    def __init__(self, nodes: list[dict]):
        tris = []
        for nd in nodes:
            if nd["class"] == 2 and is_road_mesh(nd["name"]):
                p = nd["vertices"]["pos"].astype(float)
                tris.append(p[nd["indices"].reshape(-1, 3)])
        self.tri = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.tree = cKDTree(self.tri.mean(axis=1)[:, [0, 2]]) if len(self.tri) else None
        self.cover: _Cover | None = None  # made when first asked

    def height(self, x: float, z: float, below: float | None = None, within: float | None = None) -> float | None:
        """The road's height at x/z: the highest surface there, or with `below` the highest at or under that height
        (5 cm of slack), and with `within` too no lower than `below - within`; None where there's none."""
        if self.tree is None:
            return None
        found = []
        for k in NEAR_TRIANGLES:
            found = self._heights(x, z, min(k, len(self.tri)))
            if found or k >= len(self.tri):
                break
        if below is not None:
            found = [h for h in found if h <= below + 0.05 and (within is None or h >= below - within)]
        return max(found) if found else None

    def _heights(self, x: float, z: float, k: int) -> list[float]:
        """The heights of the road surfaces at x/z among the k triangles whose centroids are nearest."""
        _, idx = self.tree.query([x, z], k=k)
        found = []
        for i in np.atleast_1d(idx):
            a, b, c = self.tri[i][:, [0, 2]]
            v0, v1, v2 = c - a, b - a, np.array([x, z]) - a
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
            v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
            if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
                ya, yb, yc = self.tri[i][:, 1]
                found.append(float(ya + u * (yc - ya) + v * (yb - ya)))
        return found

    def covers(self, xz: np.ndarray) -> np.ndarray:
        """Whether each X/Z point is over the road: `height` for many points at once."""
        if self.cover is None:
            self.cover = _Cover(self.tri)
        return np.isfinite(self.cover.top(xz))


def undefined_surfaces(mesh_names: list[str], surfaces_ini: str) -> list[str]:
    """Physics meshes whose surface KEY the layout's `surfaces.ini` doesn't define: a 1GRAVEL mesh on a track
    written without GRAVEL. WALL needs no KEY (it's deliberately left undefined)."""
    defined = surface_keys(surfaces_ini)
    return [n for n in mesh_names if n[:1].isdigit() and "WALL" not in n and not any(k in n for k in defined)]


def _kn5_checks(rep: Report, path: Path, *, whole: bool = True) -> tuple[dict, dict] | None:
    """`whole`: the layout's only KN5, so the dummies are all in it."""
    try:
        data = kn5.read(path)
    except ValueError as e:
        rep.check(False, f"{path.name}: unreadable ({e})")
        return None
    rep.check(True, f"{path.name}: reads back cleanly (v{data['version']}, no trailing bytes)")
    nodes = data["nodes"]
    names = [n["name"] for n in nodes]
    rep.check(len(set(names)) == len(names), f"{path.name}: node names unique")
    # A mesh a script turns hangs from a dummy of its own (`kn5.Kn5Mesh.pivot`); everything else is under the root.
    pivots = {n["name"] for n in nodes[1:] if n["class"] == 1 and n["children"]}
    rep.check(nodes[0]["class"] == 1 and all(n["depth"] == 1 or (n["depth"] == 2 and n.get("parent") in pivots)
                                             for n in nodes[1:]) and all(p.startswith(ROTOR) for p in pivots),
              f"{path.name}: flat tree under one root dummy")
    meshes = [n for n in nodes if n["class"] == 2]
    dummies = {n["name"]: n for n in nodes[1:] if n["class"] == 1}
    rep.check(all(m["children"] == 0 for m in meshes), f"{path.name}: no mesh has children")
    rep.check(all(len(m["vertices"]) <= kn5.MAX_VERTICES for m in meshes),
              f"{path.name}: every mesh within {kn5.MAX_VERTICES} vertices")
    rep.check(all(m["indices"].max() < len(m["vertices"]) for m in meshes), f"{path.name}: indices in range")
    rep.check(all(m["material"] < len(data["materials"]) for m in meshes), f"{path.name}: material ids in range")
    bad_keys = [m["name"] for m in meshes if m["name"][:1].isdigit()
                and sum(k in m["name"] for k in SURFACE_KEYS + ("WALL",)) != 1]
    rep.check(not bad_keys, f"{path.name}: each physics mesh matches exactly one surface key"
              + (f" (bad: {bad_keys[:5]})" if bad_keys else ""))
    for what, prefix in SCENERY_COLLIDERS:
        found = [m for m in meshes if m["name"].startswith(prefix)]
        if found:
            rep.check(all(m["renderable"] == 0 for m in found),
                      f"{path.name}: {len(found)} {what} collider meshes, all invisible")
    nrm = np.concatenate([np.zeros((0, 3)), *(m["vertices"]["normal"] for m in meshes)]).astype(float)
    rep.check(np.allclose(np.linalg.norm(nrm, axis=1), 1, atol=1e-3), f"{path.name}: unit normals")
    if whole:
        _dummy_checks(rep, path.name, dummies)
    unknown = [n for n in dummies if n.startswith("AC_") and not KNOWN_DUMMY.match(n)]
    rep.check(not unknown, f"{path.name}: no unknown AC_ names" + (f" ({unknown})" if unknown else ""))
    for name, d in dummies.items():
        m = d["matrix"][:3, :3]
        if not (np.allclose(m @ m.T, np.eye(3), atol=1e-4) and abs(np.linalg.det(m) - 1) < 1e-4):
            rep.check(False, f"{path.name}: {name} matrix is not a proper rotation")
    return data, dummies


def _dummy_checks(rep: Report, label: str, dummies: dict) -> None:
    missing = (REQUIRED_DUMMIES | {f"{g}_{side}" for g in timing_gates(dummies) for side in "LR"}) - set(dummies)
    if is_circuit(dummies):  # never both kinds: AC would time the track as a run from one end to the other
        both = sorted(n for n in dummies if n.startswith("AC_AB_"))
        rep.check(not both, f"{label}: a circuit's timing gates only" + (f" ({both})" if both else ""))
    rep.check(not missing, f"{label}: required AC_ dummies present" + (f" (missing {sorted(missing)})" if missing else ""))


def is_circuit(dummies) -> bool:
    """Whether a layout counts laps (`core.circuit`): it has a start/finish line of its own, not a start and a finish."""
    return any(n.startswith("AC_TIME_") for n in dummies)


def timing_gates(dummies) -> tuple[str, ...]:
    return LAP_GATES if is_circuit(dummies) else AB_GATES


def gate_problems(road: RoadSurface, left: np.ndarray, right: np.ndarray) -> list[str]:
    """Why a timing gate with these ends (AC positions) doesn't span the road, or nothing where it does: at least
    MIN_GATE_M long, its middle on the road and each end off it, at its own level (a road drawn under the route's
    bridge, far below, doesn't count). Where it fails, it says which part: an end on the road (a pram ramp's foot or a
    driveway's crossover, say) or the middle off it. The track stage places the gates by the same rule
    (`layout.gate_distances`' `fits`)."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    on = {where: road.height(p[0], p[2], below=p[1] + 1.0, within=2.0) is not None
          for where, p in (("middle", (left + right) / 2), ("left end", left), ("right end", right))}
    return (([] if float(np.linalg.norm(left - right)) >= MIN_GATE_M else ["too short"])
            + ([] if on["middle"] else ["middle off the road"])
            + [f"{where} on the road" for where in ("left end", "right end") if on[where]])


LAP_GAP_M = 2 * ai_line.AI_POINT_SPACING_M  # the AI line's last point is this close to its first, at most
LAP_TURN_DEG = 15.0  # and it turns no more across the start line than its bend there does, give or take this
LAP_STEP_M = 0.1  # or a step up or down off the grade
LAP_LEAD_OVER = 0.9 * ai_line.LAP_BLIND_OVER


def lap_checks(rep: Report, label: str, line: ai_line.AiLine, dummies: dict) -> None:
    """A circuit's AI line comes round to where it started, across the start/finish line, with no gap, kink or step."""
    pos = np.asarray(line.pos, dtype=float)
    gap = float(np.linalg.norm(pos[0] - pos[-1]))
    rep.check(0.1 < gap <= LAP_GAP_M, f"{label}: AI line closes on itself ({gap:.1f} m from its last point to its first)")
    before, across, after = pos[-1] - pos[-2], pos[0] - pos[-1], pos[1] - pos[0]
    turn = [float(np.degrees(np.angle(complex(b[0], -b[2]) / complex(a[0], -a[2])))) for a, b in
            ((before, across), (across, after))]  # + to the left
    # The start line can stand in a bend: 5 m apart, the points turn 16 degrees in one of 18 m (a visitor's loop, Dec 2026).
    # The bend is the file's own, worked out on road that runs on past the join, at each point and the two beside it.
    extra = np.asarray(line.extra, dtype=float)
    bend = np.degrees(gap * extra[:, 8] / np.maximum(extra[:, 4], 1.0))
    kink = [max(t - max(bend[[i - 1, i, i + 1]]), min(bend[[i - 1, i, i + 1]]) - t, 0.0) for t, i in zip(turn, (-1, 0))]
    grade = [float(v[1] / max(np.hypot(v[0], v[2]), 1e-9)) for v in (before, across, after)]
    step = abs(grade[1] - (grade[0] + grade[2]) / 2) * gap
    rep.check(max(kink) <= LAP_TURN_DEG and step <= LAP_STEP_M,
              f"{label}: AI line runs straight on across the join, or round its bend ({max(kink):.1f} degrees, {step:.2f} m)")
    ends = [dummies.get(f"{LAP_GATES[0]}_{side}") for side in "LR"]
    if all(ends):
        middle = (ends[0]["matrix"][3, :3] + ends[1]["matrix"][3, :3]) / 2
        width = float(np.linalg.norm(ends[0]["matrix"][3, :3] - ends[1]["matrix"][3, :3]))
        off = np.hypot(*(pos - middle)[:, [0, 2]].T)
        near = 0 if off[0] <= width / 2 + 1.0 else int(np.argmin(off))
        before = float(line.length[near])
        starts = f"{label}: AI line starts {f'{before:.0f} m before' if before else 'at'} the start/finish line"
        rep.check(off[near] <= width / 2 + 1.0, f"{starts} ({off[near]:.1f} m from its middle)")
        # Before it only where cars have to brake across it (`ai_line.build_lap`), read a little more freely than it was built.
        rep.check(ai_line.lap_lead(line) == 0.0, f"{starts}, where cars needn't brake for a bend past its end")
        if before:
            rep.check(before <= ai_line.LAP_LEAD_MAX_M and ai_line.lap_lead(line, before, over=LAP_LEAD_OVER) > 0.0,
                      f"{starts}, as they have to brake across that")


# From a circuit's road's edge to the middle of a pit box, at least: half a car. They're placed 1.8 m out or more, but
# the AI file's edges and heading are read back from points metres apart (1.4 m read, in game, 23 Dec 2026).
PIT_OFF_ROAD_M = 1.0


def _in_pit_lane(data: dict, dummies: dict) -> np.ndarray:
    """Whether each pit box stands on a race track's pit lane (1PITLANE meshes)."""
    tris = [nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)] for nd in data["nodes"]
            if nd["class"] == 2 and nd["name"].startswith("1PITLANE")]
    at = np.array([d["matrix"][3, [0, 2]] for n, d in dummies.items() if n.startswith("AC_PIT_")])
    if not tris:
        return np.zeros(len(at), dtype=bool)
    return np.isfinite(_Cover(np.concatenate(tris)).top(at))


PIT_LINE_REACH_M = 15.0  # a pit lane's box is at most this from the AI's line through the lane


PIT_WAY_M = 30.0  # what's read round the pit boxes: they're at most 20 m from the road's edge
PIT_WAY_HALF_M = 0.9  # half a car's width; the boxes are placed with more room (`pit_boxes`)
PIT_BANK_MAX = pit_boxes.BANK_MAX + 0.03  # the way out is read here from the AI line, there from the road's middle


def _solid_near(data: dict, at: np.ndarray) -> np.ndarray:
    """The triangles of a layout's colliders within PIT_WAY_M of the places `at` (AC positions), as a box round them all."""
    low, high = at[:, [0, 2]].min(axis=0) - PIT_WAY_M, at[:, [0, 2]].max(axis=0) + PIT_WAY_M
    out = [np.zeros((0, 3, 3))]
    for nd in data["nodes"]:
        if nd["class"] == 2 and nd["name"][:1].isdigit() and "WALL" in nd["name"]:
            t = nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)]
            xz = t[:, :, [0, 2]]
            out.append(t[((xz.min(axis=1) <= high) & (xz.max(axis=1) >= low)).all(axis=1)])
    return np.concatenate(out)


def pit_way_checks(rep: Report, label: str, dummies: dict, line: ai_line.AiLine, cover: _Cover, solid: np.ndarray,
                   in_lane: np.ndarray) -> None:
    """Between a pit box beside the road and the road: no bank (`pit_boxes.BANK_MAX`), and nothing `solid` (the colliders'
    triangles), but for the last boxes. An AI car never got over one nor past the other."""
    pits = np.array([d["matrix"][3, :3] for n, d in dummies.items() if n.startswith("AC_PIT_")])[~in_lane]
    names = [n for n in dummies if n.startswith("AC_PIT_")]
    names = [n for n, own in zip(names, in_lane, strict=True) if not own]
    if not len(pits):
        return
    i, _ = pit_boxes.beside(line, pits[:, [0, 2]])
    outlines = shapely.linestrings(solid[:, [0, 1, 2, 0]][:, :, [0, 2]]) if len(solid) else np.zeros(0, dtype=object)
    index = shapely.STRtree(outlines)
    worst, where, shut = 0.0, 0.0, {}
    for name, at, k in zip(names, pits[:, [0, 2]], i, strict=True):
        way, _, far = pit_boxes.straight_out(line, at, int(k))
        steps = np.arange(0.0, max(far, 0.0) + 0.5, pit_boxes.PATH_STEP_M)
        heights = cover.top(at + steps[:, None] * way)
        slope = pit_boxes.bank(heights)
        if slope > worst:
            worst, where = slope, float(line.length[k])
        if far <= 0.0 or not np.isfinite(heights).any():
            continue
        hit = index.query(pit_boxes.way_out_of(line, at, int(k), PIT_WAY_HALF_M), predicate="intersects")
        if len(hit) and pit_boxes.in_the_way(cover, solid[hit], float(np.nanmedian(heights))):
            shut[name] = float(line.length[k])
    rep.check(worst <= PIT_BANK_MAX, f"{label}: no bank between a pit box and the road (a slope of {worst * 100:.0f}% at the most"
              + (f", {where:.0f} m along)" if worst else ")"))
    # Where there's no more room, the last boxes may be shut in: the cars of a race from the grid don't need the way out.
    last = max((int(n.removeprefix("AC_PIT_")) for n in names if n not in shut), default=-1)
    early = [f"{n} at {m:.0f} m" for n, m in shut.items() if int(n.removeprefix("AC_PIT_")) < last]
    rep.check(not early, f"{label}: nothing solid between a pit box and the road, but for the last"
              + (f" ({len(shut)} of {len(pits)} are shut in: {', '.join(early[:4])})" if early else ""))
    if shut and not early:
        rep.warnings.append(f"{label}: {len(shut)} of {len(pits)} pit boxes stand behind a barrier, the last ones: there's no "
                            "room for more with a way out")


def pit_checks(rep: Report, label: str, dummies: dict, line: ai_line.AiLine, *, in_lane: np.ndarray | bool = False,
               lane_line: ai_line.AiLine | None = None) -> None:
    """A circuit's pit boxes stand off the road, where the game can leave a stuck car (`core.pit_boxes`): a warning
    where they don't, since a road with no room beside it keeps them on the grid. `in_lane`: which of them stand in a race
    track's pit lane, where the racing line's bends don't matter. The rest stand beside the road, as where there's no
    pit lane. The lane has its own AI line (`lane_line`) only where they all stand in it, and it has to pass them."""
    pits = np.array([d["matrix"][3, :3] for n, d in dummies.items() if n.startswith("AC_PIT_")])
    in_lane = np.broadcast_to(in_lane, len(pits))
    if lane_line is not None:
        rep.check(in_lane.all(), f"{label}: every pit box stands in the pit lane, where AI cars look for theirs")
        far = float(cKDTree(lane_line.pos[:, [0, 2]]).query(pits[:, [0, 2]])[0].max())
        rep.check(far <= PIT_LINE_REACH_M,
                  f"{label}: the pit lane's AI line passes each pit box ({far:.1f} m at the most)")
    else:
        rep.check(not in_lane.any() or not in_lane.all(), f"{label}: a pit lane with every box in it has an AI line")
    i, left = pit_boxes.beside(line, pits[:, [0, 2]])
    clear = float(np.where(left > 0, left - line.extra[i, 5], -left - line.extra[i, 6]).min())  # past the road's edge
    if clear >= PIT_OFF_ROAD_M:
        if not in_lane.all():
            rep.check(bool((np.sign(pit_boxes.bends(line)[i]) == np.sign(left))[~in_lane].all()),
                      f"{label}: the AI line bends towards each pit box beside it, so the AI leaves it in practice")
        rep.passed.append(f"{label}: {len(pits)} pit boxes off the road ({clear:.1f} m clear at the least)")
    else:
        rep.warnings.append(f"{label}: pit boxes on the road, where the game leaves stuck cars in the way of the next "
                            "lap: there's no room beside the road")


ROAD_STEP_M = 0.15  # in 25 cm along a race track's AI line: a car leaves the ground at speed (estimate)
PIT_STEP_M = 0.3  # in a metre along its pit lane's, which Cadwell Park's hill takes at 0.2 (estimate)
UNSEALED_M = 40.0  # of a pit lane's AI line in one go (estimate): where a map draws less tarmac than there is, it's under 30
SEALED = ("1ROAD", "1LINK", "1BYPASS", "1PITLANE", "1RUNOFF", "1PADDOCK", "1ACCESS", "1KERB")  # ACCESS: a service road


def race_road_checks(rep: Report, label: str, data: dict, line: ai_line.AiLine, lane_line: ai_line.AiLine) -> None:
    """A race track with a pit lane: no step in the road along the AI line, and the pit lane's AI line on tarmac. Cadwell
    Park's Club Circuit had a 0.6 m step where its hairpin joins two roads, and a way into the pits over the grass."""
    def tops(prefixes, points):
        tris = [nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)] for nd in data["nodes"]
                if nd["class"] == 2 and nd["name"].startswith(prefixes)]
        return _Cover(np.concatenate(tris) if tris else np.zeros((0, 3, 3))).top(points[:, [0, 2]])

    def along(line, step):
        s = np.append(0.0, np.cumsum(np.hypot(*np.diff(line.pos[:, [0, 2]], axis=0).T)))
        t = np.arange(0.0, s[-1], step)
        return t, np.column_stack([np.interp(t, s, c) for c in line.pos.T])

    t, points = along(line, 0.25)
    y = tops(("1ROAD", "1LINK", "1BYPASS"), points)
    y[np.abs(y - points[:, 1]) > 2.0] = np.nan  # a bridge over it
    steps = np.nan_to_num(np.abs(np.diff(y)))
    if len(steps):
        k = int(steps.argmax())
        rep.check(steps[k] <= ROAD_STEP_M,
                  f"{label}: no step in the road along the AI line ({steps[k]:.2f} m in 25 cm at the most, {t[k]:.0f} m along)")
    t, points = along(lane_line, 1.0)
    y = tops(SEALED, points)
    y[y > points[:, 1] + 2.0] = np.nan  # a bridge over it
    steps = np.nan_to_num(np.abs(np.diff(y)))
    k = int(steps.argmax()) if len(steps) else 0
    rep.check(not len(steps) or steps[k] <= PIT_STEP_M, f"{label}: no step along the pit lane's AI line "
              f"({steps[k] if len(steps) else 0:.2f} m in 1 m at the most, {t[k] if len(t) else 0:.0f} m along)")
    off = np.flatnonzero(np.diff(np.concatenate([[0], np.isnan(y).astype(int), [0]])))
    runs = off[1::2] - off[::2]
    far = int(runs.max(initial=0))
    rep.check(far <= UNSEALED_M, f"{label}: the pit lane's AI line stays on tarmac ({far} m off it in one go at the most"
              + (f", {t[off[::2][runs.argmax()]]:.0f} m along)" if far else ")"))


def numbering_checks(rep: Report, label: str, names) -> None:
    """The pit boxes and grid spots are numbered from 0 with none missing: an online server lets in no more cars than come
    before a gap (https://assettocorsamods.net/threads/problem-my-project-map-in-multiplayer.1980/)."""
    for kind in ("AC_PIT_", "AC_START_"):
        numbers = sorted(int(n.removeprefix(kind)) for n in names if re.fullmatch(kind + r"\d+", n))
        rep.check(numbers == list(range(len(numbers))), f"{label}: {kind}0 to {len(numbers) - 1}, with no number missing")


def wheel_height(road: RoadSurface, matrix: np.ndarray) -> float | None:
    """How far over the road the lowest of a car's wheels is, with the car placed at a spawn's `matrix`: under zero, that
    wheel is under the road, and the game throws the car. None with no road under any of them."""
    across, _up, along, at = np.asarray(matrix, float)[:4, :3]
    found = []
    for a in (-SPAWN_WHEEL_ALONG_M, SPAWN_WHEEL_ALONG_M):
        for b in (-SPAWN_WHEEL_ACROSS_M, SPAWN_WHEEL_ACROSS_M):
            x, y, z = at + a * along + b * across
            h = road.height(x, z, below=y + 1.0)
            if h is not None:
                found.append(y - h)
    return min(found) if found else None


def _layout_checks(rep: Report, label: str, data: dict, dummies: dict, ai_path: Path, *,
                   allow_tight_bends: bool = False, road_radius: tuple[np.ndarray, np.ndarray] | None = None,
                   signed_decks: dict[str, float] | None = None) -> None:
    """`road_radius`: the centreline's radius every metre, as (AC x/z points, radii), for the route check. Without
    it (a folder checked on its own) the road's middle is found from the AI file."""
    road = RoadSurface(data["nodes"])
    pits = [n for n in dummies if n.startswith("AC_PIT_")] if is_circuit(dummies) else []
    if pits:  # off the road, on whatever ground is there (`pit_checks`)
        at = pits_at = np.array([dummies[n]["matrix"][3, :3] for n in pits])
        tri = np.concatenate([nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)] for nd in data["nodes"]
                              if nd["class"] == 2 and is_ground_mesh(nd["name"])])
        xz = tri[:, :, [0, 2]]
        tri = tri[((xz.min(axis=1) <= at[:, [0, 2]].max(axis=0) + PIT_WAY_M)
                   & (xz.max(axis=1) >= at[:, [0, 2]].min(axis=0) - PIT_WAY_M)).all(axis=1)]
        round_pits = _Cover(tri)
        over = at[:, 1] - round_pits.top(at[:, [0, 2]])
        rep.check(bool(((over >= SPAWN_HEIGHT[0]) & (over <= SPAWN_HEIGHT[1])).all()),
                  f"{label}: {len(pits)} pit boxes sit just above the ground ({over.min():.2f} to {over.max():.2f} m)")
    for name in sorted(n for n in dummies if SPAWN.match(n) and n not in pits):
        x, y, z = dummies[name]["matrix"][3, :3]
        h = road.height(x, z, below=y + 1.0)  # the road under it, not one under the route's bridge
        ok = h is not None and SPAWN_HEIGHT[0] <= y - h <= SPAWN_HEIGHT[1]
        rep.check(ok, f"{label}: {name} sits {('%.2f m' % (y - h)) if h is not None else 'off the road'} above the road")
        least = wheel_height(road, dummies[name]["matrix"])
        if ok and least is not None and not SPAWN_WHEEL_HEIGHT[0] <= least <= SPAWN_WHEEL_HEIGHT[1]:
            rep.check(False, f"{label}: a car at {name} has a wheel {least:.2f} m above the road, on its slope there")
    numbering_checks(rep, label, dummies)
    starts = np.array([d["matrix"][3, :3] for n, d in sorted(dummies.items()) if re.fullmatch(r"AC_START_\d+", n)])
    if len(starts) > 1:
        gaps = np.linalg.norm(starts[:, None, [0, 2]] - starts[None, :, [0, 2]], axis=2)
        np.fill_diagonal(gaps, np.inf)
        rep.check(bool(gaps.min() >= GRID_CLEARANCE_M),
                  f"{label}: {len(starts)} grid spots, at least {GRID_CLEARANCE_M:.0f} m apart ({gaps.min():.1f} m)")
    for what, prefix in SCENERY_COLLIDERS:
        found = [n for n in data["nodes"] if n["class"] == 2 and n["name"].startswith(prefix)]
        if not found:
            continue
        # Every corner, not just the trunk's or pole's centre: a prism standing on the road edge is caught too.
        xz = np.unique(np.concatenate([_corners(m["vertices"]["pos"]) for m in found]), axis=0)
        on_road = int(road.covers(xz).sum())
        rep.check(on_road == 0, f"{label}: {what} colliders clear of the road ({on_road} corners over it)")
        spawns = np.array([d["matrix"][3, [0, 2]] for n, d in dummies.items() if SPAWN.match(n)])
        if len(spawns):
            gap = float(cKDTree(xz).query(spawns, workers=cpus.count())[0].min())
            rep.check(gap >= TRUNK_SPAWN_CLEARANCE_M,
                      f"{label}: {what} colliders at least {TRUNK_SPAWN_CLEARANCE_M:.0f} m from every spawn ({gap:.1f} m)")
    overhead_checks(rep, label, data, road, signed_decks)
    for gate in timing_gates(dummies):
        left, right = dummies.get(f"{gate}_L"), dummies.get(f"{gate}_R")
        if left is None or right is None:
            continue
        pl, pr = left["matrix"][3, :3], right["matrix"][3, :3]
        span = float(np.linalg.norm(pl - pr))
        why = gate_problems(road, pl, pr)
        rep.check(not why, f"{label}: {gate} gate spans the road ({span:.1f} m, ends beyond both edges)"
                  + (f": {', '.join(why)}" if why else ""))

    try:
        line = ai_line.read(ai_path)
    except (ValueError, OSError, struct.error) as e:
        rep.check(False, f"{label}: fast_lane.ai unreadable ({e})")
        return
    rep.check(True, f"{label}: fast_lane.ai v7 reads back ({len(line.pos)} points)")
    rep.check(bool(np.all(np.diff(line.length) > 0)), f"{label}: AI distances strictly increase")
    sample = line.pos[:: max(len(line.pos) // 200, 1)]
    # Against the road under each point (anything within a metre above it counts too, so a line under the road
    # still fails), not a road drawn under the route's bridge.
    lift = [p[1] - h for p in sample if (h := road.height(p[0], p[2], below=p[1] + 1.0)) is not None]
    rep.check(len(lift) > 0.9 * len(sample) and AI_HEIGHT[0] <= min(lift) and max(lift) <= AI_HEIGHT[1],
              f"{label}: AI line {min(lift):.2f}-{max(lift):.2f} m above the road" if lift else f"{label}: AI line off the road")
    circuit = is_circuit(dummies)
    if circuit:
        lap_checks(rep, label, line, dummies)
        lane_path = ai_path.with_name("pit_lane.ai")
        lane_line = ai_line.read(lane_path) if lane_path.exists() else None
        in_lane = _in_pit_lane(data, dummies)
        pit_checks(rep, label, dummies, line, in_lane=in_lane, lane_line=lane_line)
        if pits:
            pit_way_checks(rep, label, dummies, line, round_pits, _solid_near(data, pits_at), in_lane)
        if lane_line is not None:
            race_road_checks(rep, label, data, line, lane_line)
    _middle, middle_radius = road_middle(line)
    if road_radius is None:
        bend_checks(rep, label, line, allow_tight_bends=allow_tight_bends, radius=middle_radius)
    else:
        bend_checks(rep, label, line, allow_tight_bends=allow_tight_bends, radius=road_radius[1], at=road_radius[0])
    racing_line_checks(rep, label, line, road, middle_radius)
    kerb_checks(rep, label, data, dummies, line)
    vertical_checks(rep, label, line)
    bend_hint_checks(rep, label, line, road, ai_path.parents[1] / "data" / "ai_hints.ini", circuit=circuit)
    exit_clearance_checks(rep, label, line, ai_path.parents[1] / "data" / "ai_hints.ini")
    for name in sorted(n for n in dummies if re.fullmatch(r"AC_START_\d+", n)):
        m = dummies[name]["matrix"]
        rep.check(facing(line, m[3, :3], m[2, :3], circuit) > FACING_MIN, f"{label}: {name} faces the AI line's direction")


FACING_MIN = 0.8  # the cosine of the angle between a grid spot and the AI line beside it, at least


def facing(line: ai_line.AiLine, spawn: np.ndarray, forward: np.ndarray, circuit: bool) -> float:
    """The cosine of the angle between a car's nose and the AI line's own direction where it stands: a chord from the
    line's start would cut across a hairpin there and fail a spawn that faces exactly the right way."""
    i = int(np.argmin(np.linalg.norm((line.pos - np.asarray(spawn))[:, [0, 2]], axis=1)))
    k = max(int(round(2.0 / _spacing(line))), 1)  # about 2 m either side: 2 points 1 m apart, 1 point 5 m apart
    lo, hi = max(i - k, 0), min(i + k, len(line.pos) - 1)
    if circuit:  # the grid stands behind the start line, where the lap ends
        lo, hi = i - k, (i + k) % len(line.pos)
    way = line.pos[hi] - line.pos[lo]
    return float(np.asarray(forward) @ way / max(float(np.linalg.norm(way)), 1e-9))


def deck_clearance(name: str, signed: dict[str, float] | None, default: float = OVERHEAD_CLEARANCE_M) -> float:
    """The clearance a deck mesh must keep over the road: `default`, or for a real low bridge drawn at the height its
    road is signed for, that height (`signed`, by mesh-name prefix: `BRIDGE_X3_`, `RAILBRIDGE_0_`)."""
    for prefix, value in (signed or {}).items():
        if name.startswith(prefix):
            return float(value)
    return default


def _deck_gaps(meshes: list[dict], road: "RoadSurface", signed: dict[str, float] | None,
               default: float) -> tuple[float, float, float] | None:
    """Over the road, each deck vertex's height above the road at or under it, against the clearance its deck must
    keep: (the worst shortfall, that vertex's gap, its deck's clearance), or None where no deck is over the road."""
    worst = None
    for m in meshes:
        need = deck_clearance(m["name"], signed, default)
        pos = np.unique(m["vertices"]["pos"].astype(float).round(3), axis=0)
        for p in pos[road.covers(pos[:, [0, 2]])]:
            h = road.height(p[0], p[2], below=p[1])
            if h is not None and (worst is None or need - (p[1] - h) > worst[0]):
                worst = (need - (p[1] - h), p[1] - h, need)
    return worst


def overhead_checks(rep: Report, label: str, data: dict, road: "RoadSurface",
                    signed: dict[str, float] | None = None) -> None:
    """Every deck over the road (footbridges and rail bridges, `core.rail_and_paths`) clears it by
    OVERHEAD_CLEARANCE_M, or a real low bridge by the height its road is signed for (`signed`, `deck_clearance`):
    each deck vertex over the road, its height above the road at or under it."""
    decks = [n for n in data["nodes"] if n["class"] == 2 and n["name"].startswith(OVERHEAD_DECKS)
             and "_DECK" in n["name"]]
    if not decks:
        return
    worst = _deck_gaps(decks, road, signed, OVERHEAD_CLEARANCE_M)
    if worst is None:
        rep.passed.append(f"{label}: {len(decks)} deck meshes over the route, none over the road itself")
        return
    _, gap, need = worst
    rep.check(worst[0] <= OVERHEAD_TOLERANCE_M,
              f"{label}: decks over the road clear it by at least {OVERHEAD_CLEARANCE_M} m, or the height their road "
              f"is signed for ({gap:.2f} m at the worst, against {need:g} m)")


class _Cover:
    """Triangles (AC axes) bucketed on a grid, to find whether any covers a point and the highest there."""

    PAIRS = 1 << 17  # points against triangles tried at once
    CELLS = 1 << 22  # and entries in the grid, about: larger cells where enormous triangles would need more
    LOT = 1 << 18  # triangles put on the grid at once: a city's five million together took a gigabyte

    def __init__(self, tri: np.ndarray, cell: float = 4.0):
        self.tri, self.cell = tri, cell
        # Each cell's triangles, one after another in `members`, in `keys`' order (cells along x, then z).
        self.members = self.start = self.count = self.keys = np.zeros(0, dtype=np.int64)
        if not len(tri):
            return
        least, most = (np.column_stack([f(tri[:, :, i], axis=1) for i in (0, 2)]) for f in (np.min, np.max))
        while True:
            lo, hi = np.floor(least / self.cell).astype(np.int64), np.floor(most / self.cell).astype(np.int64)
            wide, deep = (hi - lo + 1).T
            if (wide * deep).sum() <= max(self.CELLS, 4 * len(tri)):
                break
            self.cell *= 2
        self.lo, self.size = lo.min(axis=0), hi.max(axis=0) - lo.min(axis=0) + 1
        del least, most, hi
        entries, filled = int((wide * deep).sum()), 0
        key, member = np.empty(entries, dtype=np.int64), np.empty(entries, dtype=np.int32)
        for i in range(0, len(tri), self.LOT):
            t, k = _spread(wide[i:i + self.LOT] * deep[i:i + self.LOT])
            t += i
            part = slice(filled, filled + len(t))
            member[part], key[part] = t, self._key(lo[t] + np.column_stack([k // deep[t], k % deep[t]]))
            filled += len(t)
        order = np.argsort(key, kind="stable")
        self.members, key = member[order], key[order]
        self.start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        self.keys, self.count = key[self.start], np.diff(np.r_[self.start, len(key)])

    def _key(self, cells: np.ndarray) -> np.ndarray:
        return (cells[:, 0] - self.lo[0]) * self.size[1] + cells[:, 1] - self.lo[1]

    def top(self, xz: np.ndarray) -> np.ndarray:
        """The highest covering triangle's height at each x/z point, NaN where none covers it."""
        xz = np.asarray(xz, float).reshape(-1, 2)
        out = np.full(len(xz), np.nan)
        if not len(self.keys) or not len(xz):
            return out
        cells = np.floor(xz / self.cell).astype(np.int64)
        within = np.flatnonzero(((cells >= self.lo) & (cells < self.lo + self.size)).all(axis=1))
        key = self._key(cells[within])
        at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        there = self.keys[at] == key
        points, at = within[there], at[there]
        if not len(points):
            return out
        batch = np.cumsum(self.count[at]) // self.PAIRS
        for some in np.split(np.arange(len(points)), np.flatnonzero(np.diff(batch)) + 1):
            self._highest(xz, points[some], at[some], out)
        return out

    def _highest(self, xz: np.ndarray, points: np.ndarray, at: np.ndarray, out: np.ndarray) -> None:
        """`top` for the points `points`, each in the cell `at`, into `out`."""
        i, k = _spread(self.count[at])
        t = self.tri[self.members[self.start[at][i] + k]]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        v0, v1, v2 = (c - a)[:, [0, 2]], (b - a)[:, [0, 2]], xz[points[i]] - a[:, [0, 2]]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        good = np.abs(den) > 1e-12
        den = np.where(good, den, 1.0)
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        inside = good & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        h = a[:, 1] + u * (c[:, 1] - a[:, 1]) + v * (b[:, 1] - a[:, 1])
        h = np.maximum.reduceat(np.where(inside, h, -np.inf), np.flatnonzero(k == 0))
        out[points] = np.where(np.isfinite(h), h, np.nan)


def _spread(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For groups of these sizes laid end to end: each item's group, and its place in the group from 0."""
    group = np.repeat(np.arange(len(counts)), counts)
    return group, np.arange(len(group)) - np.repeat(np.cumsum(counts) - counts, counts)


def _grid_in(area: shapely.Geometry, step: float) -> np.ndarray:
    """Points every `step` metres inside an area."""
    minx, miny, maxx, maxy = area.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx + step, step), np.arange(miny, maxy + step, step))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    shapely.prepare(area)
    return pts[shapely.contains_xy(area, pts[:, 0], pts[:, 1])]


# The ground's holes (`ground_holes`): an open edge is looked at beyond it, this far out, at a quarter, half and three
# quarters of its length; and only within GROUND_NEAR_M of a road, which keeps the world's edge, hundreds of metres out
# (`core.reach.TERRAIN_M`), out of it.
GROUND_PROBE_M = 0.02
# Two triangles that meet along a line where only one of them has a corner part there by the rounding of the file's 32-bit
# numbers, a tenth of a millimetre. A point that falls right on such a line isn't in a hole: this far to each side it's on
# the ground.
GROUND_SEAM_M = 0.001
GROUND_NEAR_M = 100.0


def is_ground_mesh(name: str) -> bool:
    """A physics mesh a car stands on: road, gravel or grass (not a WALL collider)."""
    return name[:1].isdigit() and "WALL" not in name and any(k in name for k in SURFACE_KEYS)


def ground_holes(data: dict, near_m: float = GROUND_NEAR_M) -> tuple[np.ndarray, int]:
    """Holes in the ground a car could fall through, in plan: points just beyond an open edge of the road, gravel and
    grass meshes that no triangle of theirs covers, within `near_m` of a road (any road mesh's vertex).

    Pieces of ground meet along shared vertices, so an edge only one triangle has (an open edge, its corners matched
    to the millimetre) is the world's edge, an edge of a piece lying over another (covered beyond it), or a hole's.
    Returns the uncovered points (AC x/z) and how many open edges were looked at."""
    ground = [nd for nd in data["nodes"] if nd["class"] == 2 and is_ground_mesh(nd["name"])]
    roads = [nd["vertices"]["pos"][:, [0, 2]].astype(float) for nd in data["nodes"]
             if nd["class"] == 2 and is_road_mesh(nd["name"])]
    if not ground or not roads:
        return np.zeros((0, 2)), 0
    # A long road's ground has millions of triangles, so what's worked out for all of them at once is kept to a few
    # numbers each: their corners as places in one list of points, and never the corners' positions.
    pos = np.concatenate([nd["vertices"]["pos"] for nd in ground])  # float32, as in the file
    first = np.cumsum([0] + [len(nd["vertices"]["pos"]) for nd in ground])
    flat = np.concatenate([_covering(nd) + at for nd, at in zip(ground, first)]).astype(np.int32)
    p, q, r = (pos[c][:, [0, 2]].astype(float) for c in _open_edges(pos, flat))
    del flat
    near = cKDTree(np.concatenate(roads)).query((p + q) / 2, distance_upper_bound=near_m, workers=cpus.count())[0]
    p, q, r = p[near <= near_m], q[near <= near_m], r[near <= near_m]
    if not len(p):
        return np.zeros((0, 2)), 0
    d = q - p
    out = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
    out *= np.where(((r - p) * out).sum(axis=1) > 0, -1.0, 1.0)[:, None]  # away from the triangle
    probes = np.concatenate([p + d * f + out * GROUND_PROBE_M for f in (0.25, 0.5, 0.75)])
    # Only the triangles that could cover a probe.
    beyond, reachable = cKDTree(probes), []
    for nd in ground:
        tri = nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)]
        xz = tri[:, :, [0, 2]]
        cen = xz.mean(axis=1)
        reach = np.hypot(*(xz - cen[:, None, :]).transpose(2, 0, 1)).max(axis=1)
        reachable.append(tri[beyond.query(cen, workers=cpus.count())[0] <= reach + 0.01])
    cover = _Cover(np.concatenate(reachable))
    holes = probes[np.isnan(cover.top(probes))]
    around = holes[:, None, :] + GROUND_SEAM_M * np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
    bare = np.isnan(cover.top(around.reshape(-1, 2))).reshape(-1, 4)  # two of the four are, on a seam along an axis
    return holes[bare.sum(axis=1) > 2], len(p)


def _covering(nd: dict) -> np.ndarray:
    """A mesh's triangles, as three places each in its vertices, but for those that cover nothing in plan (a wall
    standing in the ground)."""
    idx = nd["indices"].reshape(-1, 3).astype(np.int64)
    xz = nd["vertices"]["pos"][:, [0, 2]].astype(float)[idx]
    area = ((xz[:, 1, 0] - xz[:, 0, 0]) * (xz[:, 2, 1] - xz[:, 0, 1])
            - (xz[:, 2, 0] - xz[:, 0, 0]) * (xz[:, 1, 1] - xz[:, 0, 1]))
    return idx[np.abs(area) > 1e-9]


def _open_edges(pos: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The edges only one triangle has, matched to the millimetre: each one's two ends and its triangle's third corner,
    as places in `pos`, in the triangles' order."""
    used = np.unique(tri)
    at = np.zeros(len(pos), dtype=np.int64)
    at[used] = _same_corners(np.round(pos[used].astype(float) * 1000).astype(np.int64))
    many = int(at.max(initial=0)) + 1
    a, b = at[tri], at[np.roll(tri, -1, axis=1)]  # each triangle's edges k -> k + 1
    key = np.minimum(a, b).ravel() * many + np.maximum(a, b).ravel()
    del a, b
    order = np.argsort(key)
    key = key[order]
    new = np.concatenate([[True], key[1:] != key[:-1], [True]])  # where a run of the same edge begins
    edge = np.sort(order[new[1:] & new[:-1]])  # as (triangle * 3 + k)
    t, k = edge // 3, edge % 3
    return tri[t, k], tri[t, (k + 1) % 3], tri[t, (k + 2) % 3]


def _same_corners(corners: np.ndarray) -> np.ndarray:
    """A number for each corner (whole millimetres), the same for corners at one place. One axis is matched at a time:
    several times quicker than whole rows."""
    out = np.zeros(len(corners), dtype=np.int64)
    for axis in corners.T:
        low = int(axis.min(initial=0))
        out = np.unique(out * (int(axis.max(initial=0)) - low + 1) + axis - low, return_inverse=True)[1]
    return out


def ground_checks(rep: Report, label: str, data: dict) -> None:
    """No hole in the ground near the road (`ground_holes`): a failure, since a car leaving the road there would fall
    through the world."""
    holes, looked = ground_holes(data)
    where = ""
    if len(holes):
        spots = holes[np.unique(np.floor(holes / 5.0).astype(np.int64), axis=0, return_index=True)[1]]
        where = f": {len(holes)} points uncovered, at x/z " + "; ".join(f"{x:.0f} {z:.0f}" for x, z in spots[:5])
    rep.check(not len(holes), f"{label}: no hole in the ground within {GROUND_NEAR_M:.0f} m of a road ({looked} open "
              f"edges looked beyond){where}")


# Ground over the route's own lanes (`ground_over_road`), this far above them: less is a verge lapping an edge, more is a
# hill over a tunnel, or another leg of the route on its bank above this one.
BURIED_M = (0.3, 3.0)


def ground_over_road(data: dict) -> np.ndarray:
    """Where ground lies over the route's own road, as (AC x, z, metres above it): looked for at the middle of each of its
    triangles. On the Furka Pass (Dec 2026) the bank below a hairpin's upper leg covered the lower leg's lane for 105 m, up
    to 3.9 m high, and a car hit it at 52 km/h."""
    drawn = [nd for nd in data["nodes"] if nd["class"] == 2]
    road = [nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)].mean(axis=1) for nd in drawn
            if is_mainline_road(nd["name"])]
    if not road:
        return np.zeros((0, 3))
    at = np.concatenate(road)
    beside, near = cKDTree(at[:, [0, 2]]), [np.zeros((0, 3, 3))]
    for nd in drawn:
        if not is_ground_mesh(nd["name"]) or is_road_mesh(nd["name"]):
            continue
        tri = nd["vertices"]["pos"].astype(float)[nd["indices"].reshape(-1, 3)]
        middle = tri.mean(axis=1)
        reach = np.hypot(*(tri - middle[:, None, :])[:, :, [0, 2]].transpose(2, 0, 1)).max(axis=1)
        near.append(tri[beside.query(middle[:, [0, 2]], workers=cpus.count())[0] <= reach])
    above = _Cover(np.concatenate(near)).top(at[:, [0, 2]]) - at[:, 1]
    bad = (above > BURIED_M[0]) & (above < BURIED_M[1])
    return np.column_stack([at[bad][:, [0, 2]], above[bad]])


def buried_checks(rep: Report, label: str, data: dict) -> None:
    """No ground lies over the route's lanes (`ground_over_road`): a failure, since a car would drive into it."""
    over = ground_over_road(data)
    where = ""
    if len(over):
        spots = over[np.unique(np.floor(over[:, :2] / 20.0).astype(np.int64), axis=0, return_index=True)[1]]
        where = (f": up to {over[:, 2].max():.1f} m above it, at x/z " + "; ".join(f"{x:.0f} {z:.0f}" for x, z, _ in spots[:5]))
    rep.check(not len(over), f"{label}: no ground over the route's lanes{where}")


SEAM_OFFSET_M = 0.05  # the seam checks sample this far either side of where a stub's road meets another's
# What `stub_failures` finds wrong with a stub, and how the report says it.
STUB_FAULTS = {"not_drawn": "drawn as road along their centrelines", "seam": "joined to the road with no gap or step "
               f"over {SEAM_STEP_M * 100:.0f} cm", "hole": f"no hole in the ground within {STUB_GROUND_REACH_M:.0f} m",
               "ground_above": "no ground above their road"}


def stub_check(st: dict, s, xy, heading, half_l, half_r, frame) -> StubCheck:
    """A stub (stubs.json's record, `core.stubs`) as the checks see it, in AC x/z: its paved outline, points along its
    centreline, and pairs of points either side of its seams with the mainline's edge (away from the flares' tangent
    points, where the flare runs within centimetres of the edge) and with its own ribbon's first row. `s`, `xy`,
    `heading`, `half_l` and `half_r` are the centreline's and cross-section's arrays."""
    def ac(p):
        p = np.asarray(p, float).reshape(-1, 2)
        return frame.to_ac(p[:, 0], p[:, 1], np.zeros(len(p)))[:, [0, 2]]

    left = st["side"] == "left"
    sign = 1.0 if left else -1.0
    half = np.asarray(half_l if left else half_r, float)
    heading, xy = np.asarray(heading, float), np.asarray(xy, float)
    a, b = st["mouth"]["rows"]
    rows = np.arange(a + 2, b - 1)
    nrm = np.column_stack([-np.sin(heading[rows]), np.cos(heading[rows])]) * sign
    edge = xy[rows] + nrm * half[rows, None]
    pairs = [np.stack([edge - SEAM_OFFSET_M * nrm, edge + SEAM_OFFSET_M * nrm], axis=1)]
    r = st["rows"]
    k = int(st["ribbon_from_m"])
    hd = float(r["heading"][k])
    u, n = np.array([np.cos(hd), np.sin(hd)]), np.array([-np.sin(hd), np.cos(hd)])
    w = float(r["half_m"][k])
    across = np.asarray(r["xy"][k], float) + np.outer(np.arange(-0.9 * w, 0.9 * w + 1e-9, 0.5), n)
    pairs.append(np.stack([across - SEAM_OFFSET_M * u, across + SEAM_OFFSET_M * u], axis=1))
    seams = np.concatenate(pairs)
    centre = np.asarray(r["xy"], float)[1:-1:2]  # short of the end row, the mesh's very edge
    paved = shapely.Polygon(ac(st["outline"])).buffer(0)
    return StubCheck(paved, ac(centre), ac(seams.reshape(-1, 2)).reshape(-1, 2, 2))


# The safety net before validation (`drop_colliders_on_road`): the scenery's colliders a misplaced placement can put on
# the road, as the validator names them. A bridge's piers and abutments aren't among them: their places are planned
# round the road, and one on it is a fault to fix, not to hide.
NET_COLLIDERS = (("tree", TRUNK_MESH), ("power", POWER_COLLIDER), ("signal post", "1WALL_SIGNAL_"),
                 ("regulatory sign post", "1WALL_SIGN_"), ("parking sign post", "1WALL_PARKING_"),
                 ("parked car", "1WALL_PARKED_"), ("goal post", "1WALL_SPORTS_"),
                 ("swing and slide", "1WALL_PLAYGROUND_"),
                 ("bus stop post and shelter", "1WALL_BUSSTOP_"), ("silo, tank and tower", LANDMARK_COLLIDER))


def _components(tri: np.ndarray, n: int) -> np.ndarray:
    """Each vertex's connected piece of a mesh (vertices joined by triangles), as a label per vertex."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    tri = np.asarray(tri, np.int64).reshape(-1, 3)
    a = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    b = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _corners(pos: np.ndarray) -> np.ndarray:
    """A scenery collider's corners in x/z as they're checked against the road: as the file has them (32-bit floats), to
    the centimetre."""
    return np.asarray(pos, np.float32)[:, [0, 2]].astype(float).round(2)


def keeps_off_spawns(meshes: list) -> np.ndarray:
    """The corners (AC x and z) of every collider of a track's scene meshes that has to stand TRUNK_SPAWN_CLEARANCE_M or
    more from a spawn, as the checks take them."""
    prefixes = tuple(prefix for _, prefix in SCENERY_COLLIDERS + CLOSURE_COLLIDERS)
    found = [_corners(m.positions) for m in meshes if m.name.startswith(prefixes)]
    return np.concatenate(found) if found else np.zeros((0, 2))


def drop_colliders_on_road(meshes: list, road_meshes: list) -> tuple[list, list[dict]]:
    """A safety net before validation, so a public build never fails on a misplaced tree or post: `meshes` (scene
    meshes, AC axes) less every piece of a scenery collider (`NET_COLLIDERS`: one trunk's prism, one post's box, its
    faces' corners shared or not) with a corner over the drivable road (`road_meshes`' road surfaces, as `RoadSurface`
    reads them), the check the validator makes, at the corners it takes (`_corners`) too. Returns the meshes, a mesh with
    nothing left dropped, and a record of each piece dropped: what it was, its mesh and its centre (AC x, y, z)."""
    road = RoadSurface(mesh_nodes(road_meshes)["nodes"])
    if road.tree is None:
        return list(meshes), []
    out, dropped = [], []
    for m in meshes:
        what = next((w for w, prefix in NET_COLLIDERS if m.name.startswith(prefix)), None)
        if what is None or not len(m.triangles):
            out.append(m)
            continue
        pos = np.asarray(m.positions, float)
        # A box's faces have corners of their own at the same places: one piece, dropped whole.
        same = np.unique(pos.round(3), axis=0, return_inverse=True)[1].reshape(-1)
        label = _components(same[np.asarray(m.triangles)], int(same.max()) + 1)[same]
        over = road.covers(pos[:, [0, 2]]) | road.covers(_corners(pos))
        bad = np.unique(label[over])
        if not len(bad):
            out.append(m)
            continue
        for k in bad.tolist():
            centre = pos[label == k].mean(axis=0)
            dropped.append({"what": what, "mesh": m.name, "x": round(float(centre[0]), 2),
                            "y": round(float(centre[1]), 2), "z": round(float(centre[2]), 2)})
        out += _less(m, label, bad)
    return out, dropped


def _less(m, label: np.ndarray, bad) -> list:
    """The mesh less its pieces `bad` (of `label`, each vertex's piece), in a list: empty with nothing left."""
    keep_tri = ~np.isin(label[np.asarray(m.triangles)[:, 0]], bad)
    if not keep_tri.any():
        return []
    tri = np.asarray(m.triangles)[keep_tri]
    used, local = np.unique(tri, return_inverse=True)
    return [type(m)(m.name, m.material, m.positions[used], m.normals[used], m.uvs[used], local.reshape(tri.shape),
                    m.renderable)]


def drop_trunks(meshes: list, xz: np.ndarray, reach_m: float) -> list:
    """`meshes` less the trunk colliders centred within `reach_m` of any of `xz` (AC x, z): those of trees left out."""
    from scipy.spatial import cKDTree

    if not len(xz):
        return list(meshes)
    tree, prefix = cKDTree(np.asarray(xz, float)), dict(NET_COLLIDERS)["tree"]
    out = []
    for m in meshes:
        if not m.name.startswith(prefix) or not len(m.triangles):
            out.append(m)
            continue
        pos = np.asarray(m.positions, float)
        label = _components(m.triangles, len(pos))
        bad = [k for k in np.unique(label) if tree.query(pos[label == k][:, [0, 2]].mean(axis=0))[0] <= reach_m]
        out += _less(m, label, bad) if bad else [m]
    return out


def pieces(m) -> list[np.ndarray]:
    """The vertices (indices) of each separate piece of a mesh: one sign's face, say."""
    label = _components(m.triangles, len(m.positions))
    return [np.flatnonzero(label == k) for k in np.unique(label)]


def mesh_nodes(meshes) -> dict:
    """Scene meshes (`core.scene.Mesh`, in AC axes) as a KN5's nodes read back (`kn5.read`), for the checks that read
    one: the mesh stage checks its stubs with them before anything is written."""
    return {"nodes": [{"class": 2, "name": m.name, "vertices": {"pos": np.asarray(m.positions)},
                       "indices": np.asarray(m.triangles).ravel(), "renderable": int(m.renderable)} for m in meshes]}


def _triangles_near(node: dict, boxes: np.ndarray) -> np.ndarray:
    """A mesh node's triangles (n, 3 corners, x y z) whose own box in plan meets one of `boxes` (minx, minz, maxx,
    maxz)."""
    p = node["vertices"]["pos"].astype(float)
    a, z = p.min(axis=0, initial=np.inf), p.max(axis=0, initial=-np.inf)  # the mesh's own box, to skip most
    boxes = boxes[(boxes[:, 0] <= z[0]) & (boxes[:, 2] >= a[0]) & (boxes[:, 1] <= z[2]) & (boxes[:, 3] >= a[2])]
    if not len(boxes):
        return np.zeros((0, 3, 3))
    t = p[node["indices"].reshape(-1, 3)]
    lo, hi = t[:, :, [0, 2]].min(axis=1), t[:, :, [0, 2]].max(axis=1)
    return t[((lo[:, None, 0] <= boxes[None, :, 2]) & (hi[:, None, 0] >= boxes[None, :, 0])
              & (lo[:, None, 1] <= boxes[None, :, 3]) & (hi[:, None, 1] >= boxes[None, :, 1])).any(axis=1)]


def stub_failures(data: dict, stubs: list[tuple[object, StubCheck]]) -> dict[object, list[str]]:
    """What's wrong with each stub, by its key: `STUB_FAULTS`' keys, none if it's sound. Each is drawn as road along
    its centreline; joined to the mainline's road and its own ribbon with no gap and no step across the seam; has no
    hole in the ground round it (road, verge, skirt and terrain); and no ground above its road."""
    if not stubs:
        return {}
    boxes = np.array([j.paved.buffer(STUB_GROUND_REACH_M + 2.0).bounds for _, j in stubs])

    def triangles(select) -> np.ndarray:
        out = [_triangles_near(nd, boxes) for nd in data["nodes"] if nd["class"] == 2 and select(nd["name"])]
        return np.concatenate(out) if out else np.zeros((0, 3, 3))

    road = _Cover(triangles(is_road_mesh))
    # Ground beside a stub: grass, and a kerbed town road's footpaths (`core.kerbs`).
    ground = _Cover(triangles(lambda n: is_ground_mesh(n) and not is_road_mesh(n)))
    out: dict[object, list[str]] = {}
    for key, st in stubs:
        faults = []
        if np.isnan(road.top(st.centre)).any():
            faults.append("not_drawn")
        a, b = road.top(st.seams[:, 0]), road.top(st.seams[:, 1])
        if np.isnan(a).any() or np.isnan(b).any() or (np.abs(a - b) > SEAM_STEP_M).any():
            faults.append("seam")
        around = _grid_in(st.paved.buffer(STUB_GROUND_REACH_M), STUB_SAMPLE_M)
        if (np.isnan(road.top(around)) & np.isnan(ground.top(around))).any():
            faults.append("hole")
        on = _grid_in(st.paved.buffer(-0.05), STUB_SAMPLE_M)
        r, g = road.top(on), ground.top(on)
        if (np.isfinite(g) & np.isfinite(r) & (g > r + STUB_GROUND_CLEAR_M)).any():
            faults.append("ground_above")
        out[key] = faults
    return out


def ground_near_decks(data: dict, bridges: list[tuple[object, BridgeCheck]]) -> dict[object, np.ndarray]:
    """Where the ground (verge, skirt or terrain) stands within BRIDGE_GROUND_CLEAR_M of each open deck's underside, by
    the bridge's key: the rows of its `underside` nearest those places, in order. Only the decks with any."""
    decks = [b.deck for _, b in bridges if b.deck is not None]
    if not decks:
        return {}
    boxes = np.array([d.bounds for d in decks])
    tris = [_triangles_near(nd, boxes) for nd in data["nodes"]
            if nd["class"] == 2 and nd["name"][:1].isdigit() and "GRASS" in nd["name"]]
    ground = _Cover(np.concatenate(tris) if tris else np.zeros((0, 3, 3)))
    out = {}
    for key, b in bridges:
        if b.deck is None or b.underside is None:
            continue
        pts = _grid_in(b.deck, BRIDGE_SAMPLE_M)
        if len(pts):
            along, under = b.underside
            _, i = cKDTree(along).query(pts)
            top = ground.top(pts)
            near = np.isfinite(top) & (top > under[i] - BRIDGE_GROUND_CLEAR_M)
            if near.any():
                out[key] = np.unique(i[near])
    return out


def bridge_failures(data: dict, bridges: list[tuple[object, BridgeCheck]]) -> dict[object, list[str]]:
    """What's wrong with each of the route's own bridges, by its key: `BRIDGE_FAULTS`' keys, none if it's sound. Every
    row of each parapet's face has a collider vertex on it (`collider_gap`), and over an open deck's plan no ground
    (verge, skirt or terrain) stands within BRIDGE_GROUND_CLEAR_M of its underside (`ground_above`)."""
    if not bridges:
        return {}
    walls = [nd["vertices"]["pos"][:, [0, 2]].astype(float) for nd in data["nodes"]
             if nd["class"] == 2 and nd["name"].startswith(BRIDGE_COLLIDER)]
    wall_tree = cKDTree(np.vstack(walls)) if walls else None
    near = ground_near_decks(data, bridges)
    out: dict[object, list[str]] = {}
    for key, b in bridges:
        faults = []
        for _side, face in b.parapets:
            gap = (wall_tree.query(face, workers=cpus.count())[0] if wall_tree is not None
                   else np.full(len(face), np.inf))
            if (gap > BRIDGE_COLLIDER_GAP_M).any():
                faults.append("collider_gap")
                break
        if key in near:
            faults.append("ground_above")
        out[key] = faults
    return out


def bridge_checks(rep: Report, label: str, data: dict, bridges: list[BridgeCheck]) -> None:
    """The route's own bridges (`core.bridges`), as `bridge_failures` judges them: a warning listing them, then the
    checks. A failed check is a warning, not a failure: the mesh stage builds any open deck that fails them on the
    ground, so a fault found here is one the two disagree on."""
    if not bridges:
        return
    open_decks = sum(b.deck is not None for b in bridges)
    rep.warnings.append(f"{len(bridges)} bridge{'s' if len(bridges) != 1 else ''} with parapets on the route, "
                        f"{open_decks} of them open decks over the ground: " + "; ".join(b.label for b in bridges))
    found = bridge_failures(data, [(b.label, b) for b in bridges])
    for fault, what in BRIDGE_FAULTS.items():
        bad = [name for name, faults in found.items() if fault in faults]
        if bad:
            rep.warnings.append(f"{label}: bridges without {what}: {'; '.join(bad[:5])}")
        else:
            rep.passed.append(f"{label}: {len(bridges)} bridges with {what}")


def stub_checks(rep: Report, label: str, data: dict, junctions: list[JunctionCheck]) -> None:
    """Side roads' stubs (`core.stubs`), as `stub_failures` judges them. Warnings, not failures: the mesh stage has
    already left out every stub that fails these on its own meshes (`core.stubs.faults`), so a fault found here
    is one the two disagree on, in a side road's dressing, and a stub never costs a track its build."""
    stubs = [(j.label, j.stub) for j in junctions if j.stub is not None]
    if not stubs:
        return
    found = stub_failures(data, stubs)
    for fault, what in STUB_FAULTS.items():
        bad = [name for name, faults in found.items() if fault in faults]
        if bad:
            rep.warnings.append(f"{label}: side-road stubs not {what}: {'; '.join(bad[:5])}")
        else:
            rep.passed.append(f"{label}: {len(stubs)} side-road stubs {what}")


def roundabout_checks(rep: Report, label: str, data: dict, rings: list[RoundaboutCheck]) -> None:
    """Roundabouts drawn whole (`core.roundabouts`): each ring drawn as road along its centreline, both its ends joined
    to the road with no gap or step, no hole in the ground round it or in its island, no ground above its road; as
    `stub_failures` judges stubs. Warnings, not failures: the mesh stage has already left out every ring that fails
    these on its own meshes, so a fault found here is one the two disagree on, and a roundabout never costs a track
    its build."""
    if not rings:
        return
    rep.warnings.append(f"{len(rings)} roundabout{'s' if len(rings) != 1 else ''} drawn whole, the ring and its island, "
                        "with the exits the route doesn't take closed: " + "; ".join(r.label for r in rings))
    found = stub_failures(data, [((r.label, part), chk) for r in rings for part, chk in r.parts])
    for fault, what in STUB_FAULTS.items():
        bad = sorted({f"{name} ({part})" for (name, part), faults in found.items() if fault in faults})
        if bad:
            rep.warnings.append(f"{label}: roundabouts not {what}: {'; '.join(bad[:5])}")
        else:
            rep.passed.append(f"{label}: roundabouts' rings, ends and islands {what} ({len(rings)})")
    # Nothing stands on a ring, its exits or its island: no rail, post or sign; no tree or pole collider on a small
    # island or a big one's edge.
    zones = [(r.label, shapely.union(r.road, r.bare)) for r in rings if r.road is not None and r.bare is not None]
    for what, prefixes in (("guard rails, guide posts or signs", ("RAIL_", "1WALL_RAIL_", "FURNITURE_")),
                           ("tree or power colliders", (TRUNK_MESH, POWER_COLLIDER))):
        found_meshes = [n for n in data["nodes"] if n["class"] == 2 and n["name"].startswith(prefixes)]
        if not found_meshes or not zones:
            continue
        xz = np.concatenate([m["vertices"]["pos"][:, [0, 2]] for m in found_meshes]).astype(float)
        standing = [name for name, zone in zones if shapely.contains_xy(zone, xz[:, 0], xz[:, 1]).any()]
        rep.check(not standing, f"{label}: no {what} on a roundabout's ring, exits or island"
                  + (f" ({'; '.join(standing[:5])})" if standing else ""))


def junction_checks(rep: Report, label: str, data: dict, dummies: dict, junctions: list[JunctionCheck], *,
                    meshes: bool = True) -> None:
    """Side roads' junctions: a warning listing them, then (`meshes`) checks that no guard rail, guide post or sign
    stands in a mouth and no tree or power collider on a side road, and a warning for a timing gate end that stands
    in a mouth (the track stage moves gates clear where it can: `layout.gate_distances`)."""
    if not junctions:
        return
    if meshes:
        rep.warnings.append(f"{len(junctions)} side-road junction{'s' if len(junctions) != 1 else ''} found and kept "
                            "clear of guard rails, guide posts, signs, trees, buildings and power poles: "
                            + "; ".join(j.label for j in junctions))
        for what, prefixes, area in JUNCTION_CLEAR:
            found = [n for n in data["nodes"] if n["class"] == 2 and n["name"].startswith(prefixes)]
            if not found:
                continue
            xz = np.concatenate([m["vertices"]["pos"][:, [0, 2]] for m in found]).astype(float)
            standing = [j.label for j in junctions
                        if shapely.contains_xy(getattr(j, area), xz[:, 0], xz[:, 1]).any()]
            where = "in a side road's mouth" if area == "mouth" else "on a side road"
            rep.check(not standing, f"{label}: no {what} {where}" + (f" ({'; '.join(standing[:5])})" if standing else ""))
        stub_checks(rep, label, data, junctions)
    stuck = []
    for gate in timing_gates(dummies):
        for side in "LR":
            d = dummies.get(f"{gate}_{side}")
            if d is None:
                continue
            x, _, z = d["matrix"][3, :3]
            stuck += [f"{gate}_{side} in {j.label}" for j in junctions if shapely.contains_xy(j.mouth, x, z)]
    if stuck:
        rep.warnings.append(f"{label}: a timing gate stands in a side road's mouth, with nowhere clear to move it to: "
                            + "; ".join(stuck))
    else:
        rep.passed.append(f"{label}: timing gates clear of side roads' mouths")


def is_mainline_road(name: str) -> bool:
    """The route's own road (1ROAD_### or 1GRAVEL_###), not a side road's stub (1ROAD_J###) or a road crossing it
    (1ROAD_X###)."""
    return is_road_mesh(name) and "_J" not in name and "_X" not in name


CROSSING_CLEAR_M = CLEARANCE_M + DECK_DEPTH_M  # a crossing road under the route's road is this far below it or more


def crossing_checks(rep: Report, label: str, data: dict, crossing: CrossingCheck | None,
                    signed_decks: dict[str, float] | None = None) -> None:
    """Roads crossing the route (`core.crossing_roads`). Each bridge over the route clears its road by CLEARANCE_M
    everywhere over it, or a real low bridge by the height the route is signed for there (`signed_decks`,
    `deck_clearance`): a failure, as the plan never draws one lower. Each road drawn under the route's bridge or beyond
    a bridge over it is drawn, has no hole round it and no ground over it, as `stub_failures` judges stubs, and none
    stands over or under the route's road within CROSSING_CLEAR_M: warnings, since they're out of reach, and the mesh
    stage has already left out any that overlaps the route's ground."""
    if crossing is None:
        return
    nodes = [n for n in data["nodes"] if n["class"] == 2]
    route = RoadSurface([n for n in nodes if is_mainline_road(n["name"])])
    decks = [n for n in nodes if n["name"].startswith(DECK_MESH)]
    if decks:
        worst = _deck_gaps(decks, route, signed_decks, CLEARANCE_M)
        rep.check(worst is None or worst[0] <= 0.05,
                  f"{label}: {crossing.decks} bridge{'s' if crossing.decks != 1 else ''} over the route clear its road "
                  f"by {CLEARANCE_M} m or more, or the height it's signed for"
                  + (f" ({worst[1]:.2f} m at the worst, against {worst[2]:g} m)" if worst is not None else ""))
    if not crossing.roads:
        return
    found = stub_failures(data, list(crossing.roads))
    for fault, what in STUB_FAULTS.items():
        if fault == "seam":
            continue
        bad = [name for name, faults in found.items() if fault in faults]
        if bad:
            rep.warnings.append(f"{label}: roads crossing the route not {what}: {'; '.join(bad[:5])}")
        else:
            rep.passed.append(f"{label}: {len(crossing.roads)} pieces of road crossing the route {what}")
    xr = [n for n in nodes if is_road_mesh(n["name"]) and "_X" in n["name"]]
    if xr:
        xyz = np.concatenate([n["vertices"]["pos"] for n in xr]).astype(float)
        near = xyz[route.covers(xyz[:, [0, 2]])]
        clash = [p for p in near if (h := route.height(p[0], p[2])) is not None and abs(h - p[1]) < CROSSING_CLEAR_M]
        if clash:
            rep.warnings.append(f"{label}: {len(clash)} vertices of the roads crossing the route stand over or under "
                                f"its road within {CROSSING_CLEAR_M:.1f} m")
        else:
            rep.passed.append(f"{label}: roads crossing the route clear of its road")


def _xz(nodes: list[dict]) -> np.ndarray:
    return (np.concatenate([n["vertices"]["pos"][:, [0, 2]] for n in nodes]).astype(float) if nodes
            else np.zeros((0, 2)))


def closure_checks(rep: Report, label: str, data: dict, dummies: dict, junctions: list[JunctionCheck], *,
                   meshes: bool = True) -> None:
    """The closures on the stubs and their police cars (`core.stub_closures`): their colliders invisible, nothing solid
    within SOLID_ROAD_CLEARANCE_M of the road's edge (its own road meshes, not the stubs') or SOLID_SPAWN_CLEARANCE_M
    of a spawn: failures, since they're about driving the road. With the junctions known, every closure on a stub,
    every stub closed, and none on a side road that has no stub: warnings, since they're about a side road's dressing,
    which never costs a track its build (the mesh stage leaves out a stub whose closure stands off it,
    `core.stubs.faults`). `meshes` False checks the spawns alone (another layout of the same meshes)."""
    nodes = [n for n in data["nodes"] if n["class"] == 2]
    visual = [n for n in nodes if n["name"].startswith(CLOSURE_MESHES)]
    solid = {what: [n for n in nodes if n["name"].startswith(prefix)] for what, prefix in CLOSURE_COLLIDERS}
    walls = [n for found in solid.values() for n in found]
    if not visual and not walls:
        return
    hard = _xz(walls)
    if len(hard):
        spawns = np.array([d["matrix"][3, [0, 2]] for n, d in dummies.items() if SPAWN.match(n)])
        if len(spawns):
            gap = float(cKDTree(hard).query(spawns, workers=cpus.count())[0].min())
            rep.check(gap >= SOLID_SPAWN_CLEARANCE_M, f"{label}: closures' and police cars' colliders at least "
                      f"{SOLID_SPAWN_CLEARANCE_M:.0f} m from every spawn ({gap:.1f} m)")
    if not meshes:
        return
    for what, found in solid.items():
        if found:
            rep.check(all(n["renderable"] == 0 for n in found),
                      f"{label}: {len(found)} {what} collider meshes, all invisible")
    if len(hard):
        lo, hi = hard.min(axis=0) - SOLID_ROAD_CLEARANCE_M - 1.0, hard.max(axis=0) + SOLID_ROAD_CLEARANCE_M + 1.0
        tris = []
        for n in nodes:
            if is_mainline_road(n["name"]):
                t = n["vertices"]["pos"].astype(float)[n["indices"].reshape(-1, 3)][:, :, [0, 2]]
                near = (t.max(axis=1) >= lo).all(axis=1) & (t.min(axis=1) <= hi).all(axis=1)
                tris.append(t[near])
        tris = np.concatenate(tris) if tris else np.zeros((0, 3, 2))
        gap = (float(shapely.STRtree(shapely.polygons(tris)).query_nearest(
            shapely.points(hard), return_distance=True, all_matches=False)[1].min()) if len(tris) else np.inf)
        rep.check(gap >= SOLID_ROAD_CLEARANCE_M - 1e-3,
                  f"{label}: closures' and police cars' colliders at least {SOLID_ROAD_CLEARANCE_M:.0f} m from the "
                  f"road's edge ({gap:.1f} m)")
    stubs = [j for j in junctions if j.stub is not None]
    if not stubs:
        return
    every = _xz(visual + walls)
    paved = shapely.union_all([j.stub.paved for j in stubs])
    zone = paved.buffer(CLOSURE_ON_STUB_M)
    off = int((~shapely.contains_xy(zone, every[:, 0], every[:, 1])).sum())
    _dressing(rep, off == 0, f"{label}: closures and police cars stand on side roads' stubs"
              + (f" ({off} vertices off them)" if off else ""))
    xz = _xz([n for n in visual if n["name"].startswith("CLOSURE_")])
    bare = [j.label for j in stubs if not shapely.contains_xy(j.stub.paved, xz[:, 0], xz[:, 1]).any()]
    _dressing(rep, not bare, f"{label}: every stub closed ({len(stubs)})"
              + (f" (not {'; '.join(bare[:5])})" if bare else ""))
    skipped = [j for j in junctions if j.stub is None]
    hit = [j.label for j in skipped
           if shapely.contains_xy(shapely.union(j.mouth, j.road).difference(zone), every[:, 0], every[:, 1]).any()]
    _dressing(rep, not hit, f"{label}: no closure on a side road without a stub"
              + (f" ({'; '.join(hit[:5])})" if hit else ""))


def stage_board_checks(rep: Report, label: str, data: dict, *, line: ai_line.AiLine | None = None,
                       expected: int | None = None) -> None:
    """The rally stage boards at this layout's gates (`core.stage_boards`): failures unless they're passable (no
    collider) and none stands over the road as built; with `expected` (how many the track stage placed for this
    layout, from its `stage_boards.json`), unless this layout's KN5 holds exactly that many; and with its AI `line`,
    unless most of them face its oncoming traffic (against the line's direction beside each): its own set, not
    another layout's. A face that doesn't, among others that do, is a warning (the line beside a hairpin's other leg)."""
    nodes = [n for n in data["nodes"] if n["class"] == 2]
    boards = [n for n in nodes if n["name"].startswith(STAGE_BOARD_MESHES)]
    walls = [n for n in nodes if n["name"].startswith("1WALL_" + stage_boards.MESH_PREFIX)]
    if not boards and not walls and not expected:
        return
    rep.check(not walls and all(n["renderable"] for n in boards),
              f"{label}: stage boards passable, no collider ({len(walls)} collider meshes)")
    retro = [n for n in boards if data["materials"][n["material"]]["name"] in stage_boards.FACE_MATERIALS]
    count = sum(len(n["indices"]) // 6 for n in retro)
    if expected is not None:
        rep.check(count == expected, f"{label}: its KN5 holds its own {expected} stage boards ({count})")
    if not boards:
        return
    road = RoadSurface(data["nodes"])
    xz = np.unique(_xz(boards).round(2), axis=0)
    over = int(road.covers(xz).sum())
    rep.check(over == 0, f"{label}: stage boards stand off the road ({over} vertices over it)")
    if not retro or line is None or len(line.pos) < 2:
        return
    # Each face is one quad of 4 vertices: its middle and its normal against the line's direction nearest it.
    pos = np.concatenate([n["vertices"]["pos"] for n in retro]).astype(float).reshape(-1, 4, 3)
    nrm = np.concatenate([n["vertices"]["normal"] for n in retro]).astype(float).reshape(-1, 4, 3)[:, 0]
    mid = pos.mean(axis=1)
    _, i = cKDTree(line.pos[:, [0, 2]]).query(mid[:, [0, 2]])
    k = max(int(round(2.0 / _spacing(line))), 1)
    lo, hi = np.clip(i - k, 0, len(line.pos) - 1), np.clip(i + k, 0, len(line.pos) - 1)
    way = line.pos[hi] - line.pos[lo]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    wrong = int(((nrm * way).sum(axis=1) > -0.5).sum())
    rep.check(wrong <= len(mid) / 2, f"{label}: its stage boards face its own traffic ({wrong} of {len(mid)} don't)")
    if wrong <= len(mid) / 2:
        _dressing(rep, wrong == 0, f"{label}: every stage board faces its own traffic"
                  + (f" ({wrong} of {len(mid)} don't)" if wrong else ""))


def spectator_checks(rep: Report, label: str, data: dict) -> None:
    """The spectators (`core.spectators`): failures unless they're passable (no collider) and every one, their tape too,
    stands `SPECTATOR_CLEAR_M` or more from the road as built."""
    nodes = [n for n in data["nodes"] if n["class"] == 2]
    crowd = [n for n in nodes if n["name"].startswith(spectators.MESH_PREFIX)]
    walls = [n for n in nodes if n["name"].startswith("1WALL_" + spectators.MESH_PREFIX)]
    if not crowd and not walls:
        return
    rep.check(not walls and all(n["renderable"] for n in crowd),
              f"{label}: spectators passable, no collider ({len(walls)} collider meshes)")
    if not crowd:
        return
    road = np.concatenate([_xz([n]) for n in nodes if is_road_mesh(n["name"])])
    gap = float(cKDTree(road).query(_xz(crowd))[0].min())
    rep.check(gap >= SPECTATOR_CLEAR_M, f"{label}: spectators stand back from the road (nearest {gap:.1f} m)")


def _dressing(rep: Report, ok: bool, what: str) -> None:
    """A check on a side road's dressing (its stub or closure): passed, or a warning, never a failure."""
    (rep.passed if ok else rep.warnings).append(what if ok else f"{what}: not so; the build goes on")


def _merged(datas: list[dict]) -> dict:
    """A layout's KN5s as one: every node, and the materials they number."""
    if len(datas) == 1:
        return {"nodes": datas[0]["nodes"], "materials": datas[0]["materials"]}
    nodes, materials = [], []
    for d in datas:
        nodes += [{**n, "material": n["material"] + len(materials)} if "material" in n else n for n in d["nodes"]]
        materials += d["materials"]
    return {"nodes": nodes, "materials": materials}


def track_folder(track_dir: Path, *, allow_tight_bends: bool = False,
                 road_radius: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                 junctions: list[JunctionCheck] | None = None,
                 roundabouts: list[RoundaboutCheck] | None = None, crossing: CrossingCheck | None = None,
                 bridges: list[BridgeCheck] | None = None, signed_decks: dict[str, float] | None = None,
                 board_counts: dict[str, int] | None = None) -> Report:
    """`road_radius`: by layout label ("main", "forward", "reverse"), the centreline's radius every metre over the
    layout's AI line, as (AC x/z points, radii). The validate stage passes it from the profile, so a bend is judged
    as main's 1 m centreline line judged it. `junctions`: the side roads' junctions, for `junction_checks`, a
    roundabout's exits among them; `roundabouts`: the rings drawn whole, for `roundabout_checks`; `crossing`: the
    roads crossing the route drawn, and the bridges over it, for `crossing_checks`; `bridges`: the route's own
    bridges, for `bridge_checks`; `signed_decks`: the decks drawn at the height their road is signed for, under 4.6 m,
    by mesh-name prefix (`deck_clearance`); `board_counts`: by layout label, how many stage boards the track stage
    placed for it (`stage_board_checks`)."""
    rep = Report()
    tid = track_dir.name
    kn5_materials: set[str] = set()
    read: dict[str, tuple[dict, dict] | None] = {}
    rep.check(bool(re.fullmatch(r"[a-z0-9_]{1,32}", tid)), f"track folder name '{tid}' is valid")
    models = sorted(track_dir.glob("models_*.ini"))
    layouts = [m.stem.removeprefix("models_") for m in models] or [""]
    if models:
        rep.check(not (track_dir / "ui" / "ui_track.json").exists(), "no root ui_track.json in a multi-layout track")
    for lay in layouts:
        label = lay or "main"
        rep.check(bool(re.fullmatch(r"[a-z0-9_]{0,15}", lay)), f"layout id '{label}' is valid")
        base = track_dir / lay if lay else track_dir
        ui = track_dir / "ui" / lay if lay else track_dir / "ui"
        if lay:
            text = (track_dir / f"models_{lay}.ini").read_text(encoding="ascii")
            files = re.findall(r"^FILE=(.+?)\s*$", text, re.M)
        else:
            files = [f"{tid}.kn5"]
        rep.check(bool(files) and all((track_dir / f).exists() for f in files), f"{label}: listed KN5 files exist")
        files = [f for f in files if (track_dir / f).exists()]
        for rel in ("data/surfaces.ini", "data/map.ini", "map.png", "ai/fast_lane.ai"):
            rep.check((base / rel).exists(), f"{label}: {rel} present")
        for rel in ("ui_track.json", "preview.png", "outline.png"):
            rep.check((ui / rel).exists(), f"{label}: ui/{rel} present")
        all_dummies: dict = {}
        datas = []
        for f in files:
            if f not in read:  # layouts can share one (`core.damp`)
                read[f] = _kn5_checks(rep, track_dir / f, whole=len(files) == 1)
            res = read[f]
            if res:
                datas.append(res[0])
                kn5_materials.update(m["name"] for m in res[0]["materials"])
                all_dummies.update(res[1])
        if len(files) > 1 and datas:
            _dummy_checks(rep, label, all_dummies)
            nodes = [n["name"] for d in datas for n in d["nodes"][1:]]
            rep.check(len(set(nodes)) == len(nodes), f"{label}: node names unique across its KN5s")
        if (ui / "ui_track.json").exists():
            meta = json.loads((ui / "ui_track.json").read_text(encoding="utf-8"))
            pits = sum(1 for n in all_dummies if re.fullmatch(r"AC_PIT_\d+", n))
            rep.check(meta.get("pitboxes") == str(pits), f"{label}: pitboxes matches {pits} AC_PIT dummies")
            rep.check(isinstance(meta.get("geotags"), list) and all(isinstance(g, str) for g in meta["geotags"]),
                      f"{label}: geotags are strings")
            length_ok = isinstance(meta.get("length"), str) and UI_LENGTH.match(meta["length"])
            rep.check(bool(length_ok) and isinstance(meta.get("year"), int),
                      f"{label}: length in km with its unit, and year an integer")
        if datas and (base / "data" / "surfaces.ini").exists():
            names = [n["name"] for d in datas for n in d["nodes"] if n["class"] == 2]
            bad = undefined_surfaces(names, (base / "data" / "surfaces.ini").read_text(encoding="ascii"))
            rep.check(not bad, f"{label}: data/surfaces.ini defines every physics mesh's surface"
                      + (f" (not {bad[:5]})" if bad else ""))
        if datas:
            merged = _merged(datas)
            _layout_checks(rep, label, merged, all_dummies, base / "ai" / "fast_lane.ai",
                           allow_tight_bends=allow_tight_bends, road_radius=damp.by_layout(road_radius or {}, label),
                           signed_decks=signed_decks)
            # Every layout's KN5 holds the same meshes but for its own stage boards; and the gates differ.
            ai_path = base / "ai" / "fast_lane.ai"
            try:
                board_line = ai_line.read(ai_path)
            except (ValueError, OSError, struct.error):
                board_line = None  # `_layout_checks` fails the layout for it
            stage_board_checks(rep, label, merged, line=board_line, expected=damp.by_layout(board_counts or {}, label))
            if lay == layouts[0]:  # the same in every layout (but for a damp road, which only differs in name)
                spectator_checks(rep, label, merged)
            junction_checks(rep, label, merged, all_dummies, junctions or [], meshes=lay == layouts[0])
            closure_checks(rep, label, merged, all_dummies, junctions or [], meshes=lay == layouts[0])
            if lay == layouts[0]:
                roundabout_checks(rep, label, merged, roundabouts or [])
                crossing_checks(rep, label, merged, crossing, signed_decks)
                ground_checks(rep, label, merged)
                buried_checks(rep, label, merged)
                bridge_checks(rep, label, merged, bridges or [])
    for rel in ("ATTRIBUTION.txt", "centreline.geojson", "extension/ext_config.ini"):
        rep.check((track_dir / rel).exists(), f"{rel} present")
    if (track_dir / "extension" / "ext_config.ini").exists() and kn5_materials:
        _grass_fx_checks(rep, track_dir / "extension", kn5_materials)
    return rep


def ini_sections(text: str) -> list[tuple[str, dict[str, str]]]:
    """An ini file's sections in order, as (name, {key: value}); repeated names stay separate."""
    out: list[tuple[str, dict[str, str]]] = []
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if line.startswith("[") and line.endswith("]"):
            out.append((line[1:-1], {}))
        elif "=" in line and out:
            key, value = line.split("=", 1)
            out[-1][1][key.strip()] = value.strip()
    return out


def _grass_fx_checks(rep: Report, ext: Path, materials: set[str]) -> None:
    """Grass FX in ext_config.ini names only materials the KN5 has, and its atlas, if it has one, is there."""
    named = set()
    for name, values in ini_sections((ext / "ext_config.ini").read_text(encoding="ascii")):
        if name == "GRASS_FX" or name.startswith("GRASS_FX_ADJUSTMENT_"):
            for key in ("GRASS_MATERIALS", "MATERIALS"):
                named.update(m.strip() for m in values.get(key, "").split(",") if m.strip())
        if name == "GRASS_FX" and "TEXTURE" in values:
            rep.check((ext / values["TEXTURE"]).is_file(), f"extension/{values['TEXTURE']} (Grass FX atlas) present")
    missing = sorted(named - materials)
    rep.check(not missing, "Grass FX names only materials the KN5 has" + (f" (not {missing})" if missing else ""))
