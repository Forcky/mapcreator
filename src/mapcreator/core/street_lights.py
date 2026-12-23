"""Street lights on town roads: a column, an outreach arm and an LED lantern every so often along the kerb, lit at night.

**Where they stand is an estimate.** No open dataset the build reads gives the columns' places in Tasmania, so they are
put up by a spacing rule, not where the real ones are. What OpenStreetMap does say is followed (`lit_sides`):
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

**Keeping clear.** The mesh stage says which stations are free on each side (`Plan`): off side roads', roundabouts'
and slip ramps' mouths, driveways and their crossings, pram ramps, bridges and tunnels, and BLOCK_MARGIN_M either side
of each (Geelong's Engineering Design Note 14 keeps a pole 1 m from a driveway), and off guard rails where there's no
kerb. The track stage then places them, last, when everything else beside the road is known: CLEAR_M from every sign,
signal, blade, parking, stage-board and power post, TREE_CLEAR_M from every trunk, SPAWN_CLEAR_M from every spawn,
never under a bridge over the road, and never on the road as built, kerbs' ramps included (at a sharp bend or a
junction, the footpath beside one stretch can be the road of another). A column due somewhere taken moves along the road by up to MAX_SHIFT_M, then tries
the other side, and is left out if neither has room. So a real street tree never gives way to an estimated column.

**Light.** The lanterns' lenses are materials of their own, one per class (`LENS`), and Custom Shaders Patch makes one
downward light of each (`light_series`) under NIGHT_SMOOTH, the condition CSP's own configs switch street lights by: on
from about sunset, off by day. They have no shadows (CSP has few shadow slots, and shadows cost the most), and fade
out FADE_AT_M away; CSP's wiki says the cost is how many pixels each light's box
covers, so small boxes are what keeps the frame rate. Without CSP the columns stand unlit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from mapcreator.core import signals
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
            "POWER_POLES", "POWER_TOWERS", "BUSSTOP_", "SPECTATORS_")
PAINT = ("parking_paint", "sign_paint")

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

    def arrays(self) -> dict[str, np.ndarray]:
        return {"free_left": self.free["L"], "free_right": self.free["R"], "main": self.main, "lit": self.lit,
                "kerb_left": self.kerb["L"], "kerb_right": self.kerb["R"]}

    @classmethod
    def from_arrays(cls, a) -> "Plan":
        return cls({"L": a["free_left"], "R": a["free_right"]}, a["main"],
                   {"L": a["kerb_left"], "R": a["kerb_right"]}, a["lit"])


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


def plan(s, run, run_tags: Sequence[dict], half_l, half_r, kerb: dict | None, *, blocked: dict | None = None,
         rails: dict | None = None) -> Plan | None:
    """The stations a column may stand at, or None where the whole route is dark. `kerb`: the kerbs' weights per side as
    built; `blocked`: where nothing may stand; `rails`: guard rails, which stand behind a footpath but on a verge."""
    s = np.asarray(s, float)
    n = len(s)
    kerb = kerb if kerb is not None else {side: np.zeros(n) for side in "LR"}
    kerbed = {side: np.asarray(kerb[side], float) > 0.5 for side in "LR"}
    sides = lit_sides(s, run, run_tags, kerbed)
    if not (sides["L"].any() or sides["R"].any()):
        return None
    step = float(s[1] - s[0]) if n > 1 else 1.0
    wide = np.ones(2 * int(math.ceil(BLOCK_MARGIN_M / step)) + 1, bool)
    free = {}
    for side in "LR":
        no = np.zeros(n, bool) if blocked is None else np.asarray(blocked[side], bool).copy()
        if rails is not None:
            no |= np.asarray(rails[side], bool) & ~kerbed[side]
        # Where a kerb starts or ends the ground is part footpath, part verge.
        no |= (np.asarray(kerb[side], float) > 0) & (np.asarray(kerb[side], float) < 0.99)
        free[side] = sides[side] & ~binary_dilation(no, structure=wide)
    main = np.array([main_road(t) for t in run_tags], bool)[np.asarray(run, int)]
    main |= np.asarray(half_l, float) + np.asarray(half_r, float) >= MAIN_WIDTH_M
    return Plan(free, main, {side: np.asarray(kerb[side], float) for side in "LR"}, sides["L"] | sides["R"])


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


@dataclass
class Built:
    meshes: list[Mesh] = field(default_factory=list)
    lights: list[Light] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def records(self, s) -> list[dict]:
        return [{"kind": p.kind.key, "side": p.side, "station_m": round(float(s[p.i]), 1), "e": round(p.e, 2),
                 "n": round(p.n, 2), "shift_m": round(p.shift_m, 1)} for p in self.lights]


def due(s, p: Plan) -> list[tuple[float, Kind]]:
    """Where a light is due: every spacing of the road's class there along each lit stretch, from half of one in."""
    out, since = [], None
    for i in range(len(s)):
        if not p.lit[i]:
            since = None
            continue
        kind = MAIN if p.main[i] else LOCAL
        if since is None:
            since = s[i] - kind.spacing_m / 2
        if s[i] - since >= kind.spacing_m:
            out.append((float(s[i]), kind))
            since = s[i]
    return out


def obstacles(meshes: Sequence[Mesh], frame: LocalFrame, prefixes: tuple = STANDING) -> np.ndarray:
    """The plan places (e, n) of everything standing beside the road (`prefixes`): its meshes' vertices."""
    pts = [np.asarray(m.positions, float) for m in meshes
           if m.renderable and m.name.startswith(prefixes) and m.material not in PAINT]
    if not pts:
        return np.zeros((0, 2))
    e, n, _ = frame.from_ac(np.concatenate(pts))
    return np.column_stack([e, n])


def place(p: Plan, road: signals._Road, *, standing=(), trunks=(), spawns=(), under=None,
          on_road=None) -> tuple[list[Light], int]:
    """The lights (module notes), and how many had no clear place. `standing`, `trunks` and `spawns`: places (e, n) to
    keep CLEAR_M, TREE_CLEAR_M and SPAWN_CLEAR_M from; `under(e, n)`: whether a bridge stands over a place;
    `on_road(en)`: whether each of those places is on the road as built, any level of it."""
    s = road.s
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    keep = [(cKDTree(np.asarray(pts, float).reshape(-1, 2)), gap)
            for pts, gap in ((standing, CLEAR_M), (trunks, TREE_CLEAR_M), (spawns, SPAWN_CLEAR_M)) if len(pts)]
    reach = int(MAX_SHIFT_M / step)
    shifts = sorted(range(-reach, reach + 1), key=lambda k: (abs(k), k))
    out: list[Light] = []
    missed, turn = 0, "L"

    def at(i: int, side: str, kind: Kind) -> Light | None:
        if not p.free[side][i] or bool(p.main[i]) != (kind is MAIN):
            return None
        e, n, h = road.place(i, side, VERGE_OFFSET_M)
        if any(tree.query((e, n))[0] < gap for tree, gap in keep):
            return None
        r = (kind.column_d + COLLIDER_OVER_M) / 2 + ROAD_CLEAR_M
        if on_road is not None and np.any(on_road(np.array([[e + a * r, n + b * r] for a in (-1, 0, 1)
                                                            for b in (-1, 0, 1)]))):
            return None
        inward = road.left(i) * (-1.0 if side == "L" else 1.0)
        reach_m = kind.arm_m + kind.lantern[0]
        if under is not None and any(under(e + inward[0] * d, n + inward[1] * d) for d in (0.0, reach_m / 2, reach_m)):
            return None
        return Light(kind, side, i, e, n, h, inward)

    for station, kind in due(s, p):
        i0 = road.index(station)
        got = None
        for side in (turn, "R" if turn == "L" else "L"):
            for k in shifts:
                if 0 <= i0 + k < len(s):
                    got = at(i0 + k, side, kind)
                    if got is not None:
                        got.shift_m = k * step
                        break
            if got is not None:
                break
        if got is None:
            missed += 1
        else:
            out.append(got)
        if kind.alternate:
            turn = "R" if turn == "L" else "L"
    return out, missed


def atlas() -> signals.Atlas:
    """Galvanised steel, and the lens: near white, so it reads as glass by day."""
    img = Image.new("RGB", (64, 32), (150, 154, 153))
    ImageDraw.Draw(img).rectangle([32, 0, 63, 31], fill=(226, 228, 222))
    return signals.Atlas(img, {"galv": (0.05, 0.1, 0.45, 0.9), "lens": (0.55, 0.1, 0.95, 0.9)}, {})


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
        b.prism(p.e, p.n, p.h - 0.3, top - ARM_RISE_M + ARM_D / 2, k.column_d)
        head = np.array([p.e, p.n, top]) + inward * k.arm_m
        b.beam(foot, head, ARM_D)
        middle = head + inward * length / 2
        b.box(middle, p.inward, width, depth, length, ("galv",) * 5)
        lens = middle - np.array([0.0, 0.0, (depth + LENS_DEPTH_M) / 2])
        b.box(lens, p.inward, width - 2 * LENS_INSET_M, LENS_DEPTH_M, length - 2 * LENS_INSET_M,
              ("lens", "lens", "lens", None, "lens"), (LENS[k.key],) * 6)
        b.collider(p.e, p.n, p.h - signals.COLLIDER_BELOW_M, p.h + signals.COLLIDER_TOP_M,
                   k.column_d + COLLIDER_OVER_M)
    meshes = b.meshes(frame, MESH_PREFIX) if lights else []
    stats = {"lights": len(lights), "no_clear_place": missed,
             **{key: sum(p.kind.key == key for p in lights) for key in KINDS},
             "moved": sum(p.shift_m != 0 for p in lights), "vertices": int(sum(len(m.positions) for m in meshes))}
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
