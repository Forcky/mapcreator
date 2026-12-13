"""The route's own tunnels: a covered concrete box with walls, a roof, portals and lights, under the hill or a mound.

The maintainer's answer to the flyovers research's Q12 (17 Nov 2026): "a covered box later, as its own item", with a
preview note until then. This is that box, in the generic concrete of the route's bridges (`core.bridges`,
`core.crossing_roads`).

**Which tunnels.** The route's runs tagged `tunnel` (anything but `no`, `crossings.is_tunnel`), as the profile stage
marks them per station (`tunnel` in `centreline.npz`). Their profile is already a straight grade portal to portal, and
their camber crown only (the profile and section stages). A tunnel is left out (built as an open cutting, as before,
with a warning) where it is shorter than MIN_LENGTH_M (`short`), within END_CLEAR_M of either end of the route, where
the timing gates and the end walls stand (`ends`), or within MOUTH_CLEAR_M of a side road's, roundabout's or slip
ramp's mouth (`mouth`): the ground over its portals is raised, and a side road's stub stands on the DEM.

**The box** (`Tunnels.meshes`), on the route's ribbon (`core.mesh`):
- the verge is the bridges' kerb strip (`bridges.KERB_M` wide, `bridges.KERB_RISE_M` up), drawn as `1ROAD_TK<k>L/R`;
- a concrete wall on each kerb's outer edge, from the kerb up to the roof's underside, HEADROOM_M over the road's
  centreline (`TUNNEL_<k>`, the bridges' concrete), with an invisible collider on its face over its whole height
  (`1WALL_TUNNEL_<k>L/R`);
- the roof's underside flat across between the walls' tops (`TUNNEL_<k>_U`, the bridges' darker soffit);
- at each portal a headwall (`TUNNEL_<k>_PORTALS`): the face round the opening, from the roof's edge up to the lid's edge,
  and down each side along the skirt's first quad, sharing the ribbon's vertices on that row;
- the ground over the box (`1GRASS_TUNNEL_<k>`): the ribbon's footprint is open above the road, so a lid from the
  skirt's first column past the kerb on one side to the other's, row by row, sharing their vertices;
- lights: a small fitting on the roof's underside every LIGHT_SPACING_M (`TUNNEL_<k>_LIGHTS`, material LIGHT_MATERIAL),
  which CSP lights at all times of day (`package.ext_config_ini(tunnel_lights=)`: a `[LIGHT_SERIES_...]` with one
  light per fitting, and a material adjustment that makes the fittings glow);
- inside, less of the sky's light: the road under the roof is chunked on its own (`1ROAD_TN<n>`, `mesh.ribbon_meshes(
  shade=)`), and CSP turns ksAmbient down on it, the kerbs, the walls and the roof (`inside_shading`), so the box is
  darker than outside by day and the fittings' pools show.

**The ground** (`Tunnels.covered`, for the ribbon's skirt, the terrain and the scenery's trees): over the box and
PLATEAU_M beyond each road edge, the ground is at least the roof's top plus COVER_M (`crest`), falling at
`bridges.BATTER` (1:2) beyond that, out to `bridges.BATTER_REACH_M`; and past each portal the crest falls at the same
1:2 along the road until it meets the road. Where the DEM is higher (a tunnel through a hill) it is the DEM's. So the
skirt climbs from the kerb's edge to at least the roof's top within its first column, behind the wall, and the lid,
whose two edges are on that column, stays over the roof everywhere.
"""

from __future__ import annotations

import math
import re

import numpy as np
import shapely
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import bridges, crossing_roads, decks, mesh
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

HEADROOM_M = 5.0  # the roof's underside above the road's centreline: an estimate, above the 4.6 m kept under decks
ROOF_M = 0.5  # the roof slab's thickness
COVER_M = 0.5  # the ground stands at least this far over the roof's top
MIN_LENGTH_M = 6.0  # a tunnel shorter than this is left an open cutting
END_CLEAR_M = 30.0  # and one this close to either end of the route, where the gates and end walls stand
MOUTH_CLEAR_M = 20.0  # and one this close to a side road's, roundabout's or slip ramp's mouth
# The crest of the ground stands over the box and this far beyond the road's edge: past the skirt's furthest reach, so
# every vertex of the skirt and the lid is on it.
PLATEAU_M = mesh.VERGE_M + mesh.SKIRT_STEPS_M[-1] + 1.0
BATTER = bridges.BATTER  # beyond the plateau, and past the portals, the raised ground falls 1 m in 2
REACH_M = bridges.BATTER_REACH_M  # and is raised at most this far from the centreline
ALONG_M = bridges.BATTER_ALONG_M  # beside its nearest station only (so not past the route's ends)
KERB_M = bridges.KERB_M
KERB_RISE_M = bridges.KERB_RISE_M
COLLIDER_BELOW_M = 0.3  # the walls' colliders reach this far below the kerb, up to the roof
LIGHT_SPACING_M = 10.0  # a light fitting on the roof's underside every this many metres
LIGHT_SIZE = (0.6, 0.3, 0.08)  # each fitting: along, across, deep (CSP groups its vertices into one light)
LIGHT_CLUSTER_M = 2.0  # CSP's grouping distance for the fittings' lights: one light each, never two fittings in one

WALL_MATERIAL = crossing_roads.CONCRETE
ROOF_MATERIAL = crossing_roads.SOFFIT
KERB_MATERIAL = bridges.KERB_MATERIAL
LID_MATERIAL = "grass"
LIGHT_MATERIAL = "tunnel_light"
LIGHT_TEXTURE = "tunnel_light"
# The fittings' KN5 values: plain and matt; the glow is CSP's (`LIGHT_EMISSIVE`), since a KN5's own ksEmissive is
# zeroed for every material (`track_stage`).
LIGHT_PROPERTIES = {"ksAmbient": 0.6, "ksDiffuse": 0.6, "ksSpecular": 0.0, "ksSpecularEXP": 1.0}
# CSP (acc-extension-config wiki, "Tracks - Lights" and "Tracks - Conditions"): a condition of INPUT=ONE keeps the
# lights on by day and night (a light's default CONDITION, NightLights, is night only). The colour, strength and range
# are estimates, to tune in game.
LIGHT_CONDITION = "TUNNEL_LIGHTS"
LIGHT_EMISSIVE = "255, 236, 210, 0.02"
LIGHT_COLOUR = "1, 0.92, 0.8, 6"
LIGHT_RANGE_M = 14.0
LIGHT_FADE_AT_M = 300.0
COLLIDER_PREFIX = "1WALL_TUNNEL_"
# Inside the box by day: the 13 Dec 2026 in-game test (Heysen Tunnels, CSP 0.2.11) found the sky's ambient light
# lights the walls, roof and road inside as brightly as shade outside, so the fittings' pools don't show. CSP's
# `[SHADER_REPLACEMENT_...]` (acc-extension-config wiki, "General - Shader replacements": targets `MESHES`, with
# `PROP_n = ksAmbient, value`, static, "applied once ... during loading") turns ksAmbient down on the inside
# surfaces only. The road and kerbs outside are 0.35, the concrete 0.4: a guess at about a quarter, to tune in game.
INSIDE_AMBIENT = 0.1
# The meshes inside the box: the road chunks under the roof (`mesh.ribbon_meshes(shade=)`), the kerb strips, the
# walls and the roof. Not the portals' headwalls, the lights or the lid, which face the outside or glow.
INSIDE_MESHES = re.compile(rf"^(1ROAD|1GRAVEL|1DIRT)_{mesh.SHADED_PREFIX}\d+$|^1ROAD_TK\d+[LR]$|^TUNNEL_\d+(_U)?(_\d+)?$")
REASONS = {"short": f"it's shorter than {MIN_LENGTH_M:g} m",
           "ends": f"it's within {END_CLEAR_M:g} m of an end of the route, where the gates stand",
           "mouth": f"a side road, roundabout or slip ramp meets the route within {MOUTH_CLEAR_M:g} m of it"}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    return bridges._runs(mask)


# -- the plan ----------------------------------------------------------------------------------------------------------

def plan(c, *, mouths: dict[str, np.ndarray] | None = None, names: list[str] | None = None) -> list[dict]:
    """The route's tunnels, as tunnels.json lists them. `c` is the centreline (`centreline.npz`: s, tunnel, z, z_raw,
    run), `mouths` the side roads', roundabouts' and slip ramps' mouths per side, `names` each run's way name."""
    s = np.asarray(c["s"], float)
    n = len(s)
    if "tunnel" not in c or not np.asarray(c["tunnel"]).any():
        return []
    cover = np.asarray(c["z_raw"], float) - np.asarray(c["z"], float)
    step = float(s[1] - s[0]) if n > 1 else 1.0
    blocked = np.zeros(n, bool)
    if mouths is not None:
        blocked = binary_dilation(np.asarray(mouths["L"], bool) | np.asarray(mouths["R"], bool),
                                  structure=np.ones(2 * int(math.ceil(MOUTH_CLEAR_M / step)) + 1))
    out = []
    for i0, i1 in _runs(np.asarray(c["tunnel"], bool)):
        g = cover[i0:i1 + 1]
        finite = g[np.isfinite(g)]
        rec = {"id": len(out), "rows": [int(i0), int(i1)], "from_m": round(float(s[i0]), 1),
               "to_m": round(float(s[i1]), 1), "length_m": round(float(s[i1] - s[i0]), 1),
               "cover_max_m": round(float(finite.max()), 2) if len(finite) else None, "look": "box", "left_out": None}
        if names is not None and "run" in c:
            rec["name"] = names[int(np.asarray(c["run"])[i0])]
        if s[i1] - s[i0] < MIN_LENGTH_M:
            rec.update(look="open", left_out="short")
        elif s[i0] - s[0] < END_CLEAR_M or s[-1] - s[i1] < END_CLEAR_M:
            rec.update(look="open", left_out="ends")
        elif blocked[i0:i1 + 1].any():
            rec.update(look="open", left_out="mouth")
        out.append(rec)
    return out


def boxes(tunnels: list[dict]) -> list[dict]:
    """The tunnels built as boxes."""
    return [t for t in tunnels if t["look"] == "box"]


def warning(t: dict) -> str:
    """The build's warning for a tunnel left an open cutting."""
    name = t.get("name") or "a tunnel"
    return (f"{name} at {t['from_m'] / 1000:.2f} km ({t['length_m']:.0f} m) is built as an open cutting, not a covered "
            f"tunnel: {REASONS[t['left_out']]}.")


def wall_masks(tunnels: list[dict], n: int) -> dict[str, np.ndarray]:
    """Where a tunnel's wall (and the kerb strip under it) stands on each side, station by station."""
    m = np.zeros(n, bool)
    for t in boxes(tunnels):
        i0, i1 = t["rows"]
        m[i0:i1 + 1] = True
    return {"L": m.copy(), "R": m.copy()}


def layout_intervals(tunnels: list[dict], s: np.ndarray, reverse: bool) -> list[tuple[float, float]]:
    """Each box as (from, to) metres from a layout's start, for the timing gates to keep out of."""
    s = np.asarray(s, float)
    total = float(s[-1] - s[0])
    out = []
    for t in boxes(tunnels):
        i0, i1 = t["rows"]
        a, b = float(s[i0] - s[0]), float(s[i1] - s[0])
        out.append((total - b, total - a) if reverse else (a, b))
    return sorted(out)


# -- the ground --------------------------------------------------------------------------------------------------------

def _normals(heading: np.ndarray) -> np.ndarray:
    return np.column_stack([-np.sin(heading), np.cos(heading)])


def crest(c, tunnels: list[dict]) -> np.ndarray:
    """Per station, the least height of the ground beside the road (NaN where it isn't raised): over each box the roof's
    top plus COVER_M, and past each portal that falling at BATTER along the road until it meets the road."""
    s = np.asarray(c["s"], float)
    z = np.asarray(c["z"], float)
    out = np.full(len(s), np.nan)
    for t in boxes(tunnels):
        i0, i1 = t["rows"]
        out[i0:i1 + 1] = np.fmax(out[i0:i1 + 1], z[i0:i1 + 1] + HEADROOM_M + ROOF_M + COVER_M)
        for portal, side in ((i0, slice(None, i0)), (i1, slice(i1 + 1, None))):
            top = z[portal] + HEADROOM_M + ROOF_M + COVER_M
            fall = top - BATTER * np.abs(s[side] - s[portal])
            up = fall > z[side]
            seg = out[side]
            seg[up] = np.fmax(seg[up], fall[up])
            out[side] = seg
    return out


def covered(sample, c, sec, tunnels: list[dict]):
    """`sample` (a DEM sampler) with the ground beside each box raised to its `crest` over PLATEAU_M beyond the road's
    edge, falling at BATTER beyond that, out to REACH_M from the centreline: `max(ground, crest - BATTER x distance
    past the plateau)`. `sample` itself where no tunnel is built as a box."""
    top = crest(c, tunnels)
    rows = np.isfinite(top)
    if not rows.any():
        return sample
    xy = np.asarray(c["xy"], float)
    nrm = _normals(np.asarray(c["heading"], float))
    half = {"L": np.asarray(sec["half_left"], float), "R": np.asarray(sec["half_right"], float)}
    tree = cKDTree(xy)

    def raised(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        h = np.array(sample(x, y), dtype=float, copy=True)
        pts = np.column_stack([x.ravel(), y.ravel()])
        d, i = tree.query(pts, distance_upper_bound=REACH_M, workers=cpus.count())
        near = np.isfinite(d)
        near[near] = rows[i[near]]
        if not near.any():
            return h
        k = i[near]
        rel = pts[near] - xy[k]
        lateral = (rel * nrm[k]).sum(axis=1)
        along = np.abs((rel * nrm[k][:, ::-1] * [1.0, -1.0]).sum(axis=1))
        beside = along <= ALONG_M
        idx = np.flatnonzero(near)[beside]
        k, lateral = k[beside], lateral[beside]
        if not len(k):
            return h
        out = np.where(lateral > 0, half["L"][k], half["R"][k]) + PLATEAU_M
        least = top[k] - BATTER * np.maximum(np.abs(lateral) - out, 0.0)
        flat = h.reshape(-1)
        flat[idx] = np.fmax(flat[idx], least)
        return flat.reshape(h.shape)

    return raised


# -- the box -----------------------------------------------------------------------------------------------------------

def _merge(a: dict, b: dict) -> dict:
    """Two sets of `mesh.build_ribbon` verge overrides (width, rise per station; NaN width where unset): `a`'s where
    set, else `b`'s."""
    out = dict(b)
    for key, (w, r) in a.items():
        if key in out:
            w0, r0 = out[key]
            use = np.isfinite(np.asarray(w, float))
            out[key] = (np.where(use, w, w0), np.where(use, r, r0))
        else:
            out[key] = (w, r)
    return out


def merged_verges(*sets: dict) -> dict:
    """The verge overrides of the bridges and the tunnels together (they never share a station)."""
    out: dict = {}
    for v in sets:
        out = _merge(v, out) if out else dict(v)
    return out


class Tunnels:
    """The route's tunnels for one build: the plan (`plan`), and what the ribbon, the ground and the meshes need.

    Use in the mesh stage's order: `verges` and `covered` for the ribbon; `covered` again for the terrain's ground;
    `kerb` for the road's meshes; then `meshes` for the box, on the ribbon as built."""

    def __init__(self, tunnels: list[dict], c, sec):
        self.tunnels = tunnels
        self.c, self.sec = c, sec
        self.n = len(c["s"])
        self.walls = wall_masks(tunnels, self.n)
        z = np.asarray(c["z"], float)
        self.roof = np.where(self.walls["L"], z + HEADROOM_M, np.nan)  # the roof's underside, per station
        self.stats: dict = {}

    def __bool__(self) -> bool:
        return bool(boxes(self.tunnels))

    def verges(self) -> dict:
        """`mesh.build_ribbon`'s `verge_l`/`verge_r`: the kerb strip on each side in a box."""
        out = {}
        for side in "LR":
            out[f"verge_{side.lower()}"] = (np.where(self.walls[side], KERB_M, np.nan), np.full(self.n, KERB_RISE_M))
        return out

    def covered(self, sample):
        return covered(sample, self.c, self.sec, self.tunnels)

    def shade(self) -> np.ndarray:
        """`mesh.ribbon_meshes(shade=)`: True for each quad under a box's roof (between its portals' rows)."""
        out = np.zeros(max(self.n - 1, 0), bool)
        for t in boxes(self.tunnels):
            i0, i1 = t["rows"]
            out[i0:i1] = True
        return out

    def kerb(self) -> dict[str, np.ndarray]:
        """`mesh.ribbon_meshes(kerb=)`: the quads whose verge is the kerb strip, per side."""
        return {side: m[:-1] & m[1:] for side, m in self.walls.items()}

    def records(self) -> list[dict]:
        return [dict(t) for t in self.tunnels]

    def meshes(self, rb: mesh.Ribbon, frame: LocalFrame) -> tuple[list[Mesh], dict]:
        """Each box's meshes, and a summary."""
        out: list[Mesh] = []
        s = np.asarray(self.c["s"], float)
        stats = {"tunnels": len(self.tunnels), "boxes": 0, "lights": 0, "left_out": [
            {"id": t["id"], "reason": t["left_out"]} for t in self.tunnels if t["left_out"]]}
        for t in boxes(self.tunnels):
            k = t["id"]
            i0, i1 = t["rows"]
            rows = np.arange(i0, i1 + 1)
            concrete, portals, roof, lights = [], [], [], []
            for side in "LR":
                out.append(bridges._kerb_mesh(f"1ROAD_TK{k}{side}", rb, side, i0, i1, frame))
                wall, line, base = self._wall(rb, side, rows)
                concrete.append(wall)
                out.append(_collider(f"{COLLIDER_PREFIX}{k}{side}", line, base - COLLIDER_BELOW_M, self.roof[rows],
                                     frame))
            roof.append(self._roof(rb, rows))
            for row in (i0, i1):
                face = self._headwall(rb, row, outward=-1.0 if row == i0 else 1.0)
                if face is not None:
                    portals.append(face)
            fittings = self._lights(rows)
            lights += fittings
            out += decks.meshes(f"TUNNEL_{k}", WALL_MATERIAL, concrete, frame)
            out += decks.meshes(f"TUNNEL_{k}_U", ROOF_MATERIAL, roof, frame)
            out += decks.meshes(f"TUNNEL_{k}_PORTALS", WALL_MATERIAL, portals, frame)
            if lights:
                out += decks.meshes(f"TUNNEL_{k}_LIGHTS", LIGHT_MATERIAL, lights, frame)
            out.append(self._lid(f"1GRASS_TUNNEL_{k}", rb, i0, i1, frame))
            stats["boxes"] += 1
            stats["lights"] += len(fittings)
            t["lights"] = len(fittings)
            t["length_covered_m"] = round(float(s[i1] - s[i0]), 1)
        stats["meshes"] = len(out)
        stats["vertices"] = int(sum(len(m.positions) for m in out))
        self.stats = stats
        return out, stats

    def _col(self, rb: mesh.Ribbon, side: str) -> int:
        """The kerb's outer column on `side`: where the wall stands."""
        return rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop

    def _wall(self, rb: mesh.Ribbon, side: str, rows: np.ndarray):
        """The wall on `side`: from the kerb's outer edge up to the roof's underside, facing the road. Returns the face,
        its plan line and the kerb's heights along it."""
        k = self._col(rb, side)
        line = np.column_stack([rb.e[rows, k], rb.n[rows, k]])
        base = rb.h[rows, k]
        top = self.roof[rows]
        nrm = _normals(np.asarray(self.c["heading"], float)[rows]) * (-1.0 if side == "L" else 1.0)
        inward = np.column_stack([nrm, np.zeros(len(rows))])
        s = np.asarray(self.c["s"], float)[rows]
        face = bridges._face(np.column_stack([line, base]), np.column_stack([line, top]), inward, s, (base, top))
        return face, line, base

    def _roof(self, rb: mesh.Ribbon, rows: np.ndarray) -> decks.Piece:
        """The roof's underside, flat across between the walls' tops, facing down."""
        kl, kr = self._col(rb, "L"), self._col(rb, "R")
        left = np.column_stack([rb.e[rows, kl], rb.n[rows, kl], self.roof[rows]])
        right = np.column_stack([rb.e[rows, kr], rb.n[rows, kr], self.roof[rows]])
        down = np.tile([0.0, 0.0, -1.0], (len(rows), 1))
        return bridges._face(left, right, down, np.asarray(self.c["s"], float)[rows], None)

    def _headwall(self, rb: mesh.Ribbon, row: int, outward: float) -> decks.Piece | None:
        """The portal's face on `row`: round the opening (the walls and the roof's edge), from the ribbon's skirt's first
        column on each side up to the lid's edge between them, through the ribbon's own vertices on that row. None where
        that outline isn't a simple polygon."""
        xy = np.asarray(self.c["xy"], float)[row]
        hd = float(self.c["heading"][row])
        nrm = np.array([-math.sin(hd), math.cos(hd)])
        kl, kr = self._col(rb, "L"), self._col(rb, "R")
        u = (np.column_stack([rb.e[row], rb.n[row]]) - xy) @ nrm  # lateral offsets, left positive
        h = rb.h[row]
        roof = float(self.roof[row])
        ring = [(u[kl - 1], h[kl - 1]), (u[kl], h[kl]), (u[kl], roof), (u[kr], roof), (u[kr], h[kr]),
                (u[kr + 1], h[kr + 1])]
        poly = shapely.Polygon(ring)
        if not poly.is_valid or poly.area <= 0:
            return None
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
        pts = np.asarray(ring, float)
        tri = []
        for t in tris:
            coords = np.asarray(t.exterior.coords)[:3]
            idx = [int(np.argmin(np.hypot(pts[:, 0] - a, pts[:, 1] - b))) for a, b in coords]
            if len(set(idx)) == 3:
                tri.append(idx)
        if not tri:
            return None
        # In place, the ribbon's own vertices (the roof's two corners on the kerbs' outer edges), so the seams match.
        cols = [kl - 1, kl, kl, kr, kr, kr + 1]
        pos = np.column_stack([rb.e[row, cols], rb.n[row, cols], pts[:, 1]])
        facing = np.array([math.cos(hd), math.sin(hd), 0.0]) * outward
        nrm3 = np.tile(facing, (len(pos), 1))
        uv = pts / bridges.CONCRETE_TILE_M
        return bridges._oriented(pos, nrm3, uv, np.asarray(tri, np.int64))

    def _lid(self, name: str, rb: mesh.Ribbon, i0: int, i1: int, frame: LocalFrame) -> Mesh:
        """The ground over the box: from the left skirt's first column (past the kerb) to the right's, row by row, on
        their vertices. Not out to the skirt's outer edge: past its first column the skirt is the ground itself, and on
        the crest's plateau a lid over it would lie in the same plane."""
        sl = slice(i0, i1 + 1)
        cols = [self._col(rb, "L") - 1, self._col(rb, "R") + 1]
        pos = frame.to_ac(rb.e[sl][:, cols], rb.n[sl][:, cols], rb.h[sl][:, cols]).reshape(-1, 3)
        tri = mesh._grid_triangles(i1 - i0 + 1, 2)
        return mesh._mesh(name, LID_MATERIAL, pos, tri, pos[:, [0, 2]] / 6.0)

    def _lights(self, rows: np.ndarray) -> list[decks.Piece]:
        """A fitting on the roof's underside over the centreline every LIGHT_SPACING_M, from half that in from each
        portal."""
        s = np.asarray(self.c["s"], float)
        xy = np.asarray(self.c["xy"], float)
        hd = np.asarray(self.c["heading"], float)
        a, b = float(s[rows[0]]), float(s[rows[-1]])
        if b - a < LIGHT_SPACING_M / 2:
            return []
        out = []
        length, width, depth = LIGHT_SIZE
        for at in np.arange(a + LIGHT_SPACING_M / 2, b - LIGHT_SIZE[0], LIGHT_SPACING_M):
            i = int(np.clip(np.searchsorted(s, at), rows[0], rows[-1]))
            top = float(self.roof[i])
            out.append(decks.box(xy[i], np.array([math.cos(hd[i]), math.sin(hd[i])]), length, width, top - depth,
                                 top))
        return out


def _collider(name: str, line: np.ndarray, bottom: np.ndarray, top: np.ndarray, frame: LocalFrame) -> Mesh:
    """An invisible wall on a tunnel wall's face, from `bottom` to `top` at each point, both windings."""
    n = len(line)
    lo = frame.to_ac(line[:, 0], line[:, 1], bottom)
    hi = frame.to_ac(line[:, 0], line[:, 1], top)
    pos = np.empty((2 * n, 3))
    pos[0::2], pos[1::2] = lo, hi
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    uv = np.column_stack([np.repeat(dist / 4.0, 2), np.tile([1.0, 0.0], n)])
    i = np.arange(n - 1) * 2
    front = np.concatenate([np.column_stack([i, i + 2, i + 1]), np.column_stack([i + 1, i + 2, i + 3])])
    tri = np.concatenate([front, front[:, [0, 2, 1]]])
    d = np.diff(line, axis=0)
    t = np.vstack([d, d[-1:]])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    side = np.repeat(np.column_stack([-t[:, 1], np.zeros(n), -t[:, 0]]), 2, axis=0)
    return Mesh(name, bridges.RAIL_MATERIAL, pos.astype(np.float32), side.astype(np.float32), uv.astype(np.float32),
                tri.astype(np.int64), renderable=False)


# -- CSP ---------------------------------------------------------------------------------------------------------------

def light_condition() -> dict[str, str]:
    """The lights' condition for `package.ext_config_ini`: always on."""
    return {"NAME": LIGHT_CONDITION, "INPUT": "ONE"}


def inside_meshes(names) -> list[str]:
    """The meshes inside the tunnels' boxes, of `names` (a track's mesh names), in order."""
    return [n for n in names if INSIDE_MESHES.match(n)]


def inside_shading(names: list[str]) -> dict[str, str]:
    """The `[SHADER_REPLACEMENT_...]` keys that turn the sky's ambient light down inside the boxes."""
    return {"ACTIVE": "1", "DESCRIPTION": "tunnels: less sky light inside, so the lights show by day",
            "MESHES": ", ".join(names), "PROP_0": f"ksAmbient, {INSIDE_AMBIENT:g}"}


def light_series() -> dict[str, str]:
    """The `[LIGHT_SERIES_...]` keys: one downward light per fitting (CSP groups a mesh's vertices within
    CLUSTER_THRESHOLD into one light), on at all times, without shadows."""
    return {"ACTIVE": "1", "DESCRIPTION": "tunnel lights", "MATERIALS": LIGHT_MATERIAL,
            "CLUSTER_THRESHOLD": f"{LIGHT_CLUSTER_M:g}", "OFFSET": "0, -0.1, 0", "DIRECTION": "0, -1, 0",
            "SPOT": "140", "RANGE": f"{LIGHT_RANGE_M:g}", "COLOR": LIGHT_COLOUR, "CONDITION": LIGHT_CONDITION,
            "FADE_AT": f"{LIGHT_FADE_AT_M:g}", "FADE_SMOOTH": "50", "SHADOWS": "0"}
