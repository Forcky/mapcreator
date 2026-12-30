"""The route's own bridges: open decks, parapets, abutments and piers; and 1:2 batters on fills.

The maintainer's answers to the flyovers research (17 Nov 2026) this follows:
- **Q2:** a tagged bridge whose DEM gap is at least OPEN_GAP_M is an open deck over the real terrain, with concrete
  parapets, abutments, and piers about every PIER_SPAN_M (a guess at a typical beam span) where the gap is over
  PIER_GAP_M. A shallower tagged bridge keeps the road on the ground, with the parapets. Untagged fills
  (`profile.narrow_dips`, mostly culverts) stay embankments, with a 1:2 batter instead of a near-vertical skirt.
- **Q3:** one generic style: a concrete beam deck with a concrete barrier and one steel rail. Since Dec 2026 an old
  masonry arch bridge that a source says is one has its own (`core.stone_arches`: `plan(masonry=)`): the same open
  span, kerb strip, colliders and ground, with stone parapets, arches and piers in place of the concrete ones, no
  steel rail and no reflectors. One that a road authority's register lists as timber is drawn as timber
  (`core.timber_bridges`: `plan(timber=)`), its piers closer together.
- **Q4:** the parapet is solid, and its collider is flush with the barrier's face, so the collision is where the eye
  sees it, with no invisible wall above it: 1.0 m high on the barrier's line, as the guard rails' are
  (`core.roadside`).
- **Q5:** the deck's edges are a concrete kerb and footway strip KERB_M wide instead of the 2 m grass verge, with
  reflectors on the parapet instead of guide posts. The kerb's physics is ROAD: a car that runs wide on a bridge is on
  concrete, not grass.

**Which bridges.** The route's runs tagged `bridge` (anything but `no` or `low_water_crossing`, `crossings.is_bridge`),
as the profile stage marks them per station (`bridge` in `centreline.npz`). Their profile is already a straight grade
between their ends and their camber crown only (both from the profile and section stages). The gap is the profile's
height over the DEM's ground under the centreline, `z - z_raw` (none over the sea: taken as deep).

**The plan** (`plan`, run by the mesh stage; `04_mesh/bridges.json`, its format in docs/ac-format.md):
- **Every tagged bridge** of two stations or more gets the kerb strip and a parapet on both sides, its whole length,
  except across a side road's mouth on that side (`core.junctions`), where neither stands.
- **The open span:** where a bridge's gap reaches OPEN_GAP_M, from the first station where it does to the last, kept
  END_ROWS from the road's ends and MOUTH_CLEAR_M from any side road's mouth. Shorter than MIN_OPEN_M, the bridge is
  built on the ground. Its two end rows are the abutments.
- **Piers** in an open span over PIER_SPAN_M long whose gap is over PIER_GAP_M: the span split into stretches of
  about PIER_SPAN_M, a pier at each split where the gap there is over PIER_GAP_M.
- **On coarse ground** (a bridge most of whose stations aren't `fine` in `centreline.npz`: a coarse DEM, or a coarse
  stretch of a fine grid), the DEM can't see the gully or river under a bridge, and the profile, which now keeps to
  the DEM (`profile.limit_grade`), runs over it on the ground. There the gap is taken as at least an assumed one
  (`assumed_gap`): ABUT_GAP_M at the bridge's ends, deepening at COARSE_BANK along it to `coarse_depth` of its length.
  The open span and piers follow from that, and the ground under and beside the open span is carved down to it
  (`carved`). The profile isn't touched, so neither are the road's grades. A bridge with a road, railway or path
  crossing under it (`under`) is left to its DEM gap: what runs under is drawn on the DEM.

**The road and the ground** (the mesh stage, through `core.mesh`):
- **The kerb strip** is the ribbon's own verge column moved in to KERB_M from the road's edge and raised KERB_RISE_M
  above it (`mesh.build_ribbon(verge_l=, verge_r=)`), so it shares the road's edge vertices and meets the grass verge
  beside the bridge in one ribbon, with no crack. It's drawn here as `1ROAD_BK<k>L/R`, material `kerb` (the
  roundabout island's concrete, `core.roundabouts`); the grass verge leaves it out (`mesh.ribbon_meshes(kerb=)`).
- **The open span's rows leave the terrain's footprint** (`mesh.Footprint.spans`), so the terrain runs on under the
  deck, from the DEM. There's no skirt, so no embankment. At each abutment row an **abutment face** drops from the
  deck's edge row to the ground: a concrete wall whose foot is a copy of the row ABUT_SET_M into the span at the
  ground's height there (`edges`), and the terrain meets that foot, so the wall, the road and the ground share
  every vertex where they meet. Its two outer corners are the kerb's outer edge, where the ground beside the
  bridge's end (the skirt, then the terrain) meets the row as it meets the road's on the ground: the ground covers
  everything round the abutment in plan, with no gap a car could find.
- **Under the deck** the ground is kept at least CLEAR_M below the underside (`ground`, as `water.lowered` lowers it
  under water), over the deck's plan and GUARD_M beyond. On coarse ground it's first carved to the assumed gap under
  the open span, rising at BATTER from GUARD_M beyond the fascias to meet the DEM (`carved`). Points under the deck and along its edges join the terrain
  (`edges`), so its triangles follow the ground there, never a long one from an abutment's foot to the other's. They
  start GROUND_END_M past each abutment, so the ground rising to an abutment's outer corner, at the deck's level,
  stays within the deck's first metre. A road drawn under the deck (`core.crossing_roads`) stands its skirt on the
  ground kept clear there too (`Decks.capped`), and its verges and skirts are held down in every quad that reaches
  under the deck, so none climbs in from a vertex on the bank beside it (`Decks.hold`); its road is never moved. The
  cap runs from row to row, each row's held to its neighbours' (`_Span.held`, `Decks.cap_at`): the checks read the
  underside at their point's nearest row, so on a grade a cap stepping at half way left the ground up to the grade x
  1 m nearer their line than CLEAR_M.
- **Batters** (`ground`, and the ribbon's skirt): on untagged fills (`filled` in `centreline.npz`, less bridges,
  tunnels and the humps under crossing roads), padded by BATTER_PAD_M, and on bridges' closed stretches and their
  approaches, padded by BATTER_APPROACH_M, the ground beside the road is at least `verge - BATTER x distance` past
  the verge's edge, out to BATTER_REACH_M: a 1:2 batter down to where it meets the ground.

**The structure** (`Decks.meshes`), all visual but the colliders, in the generic style the bridges over the route have
(`core.decks`, its barrier, rail, posts, headstocks and columns, and `core.crossing_roads`'s materials):
- the parapet (`BRIDGE_<k>`, material `bridge_concrete`, as the bridges over the route): a concrete barrier PARAPET_W thick and PARAPET_H high on the kerb's
  outer edge, its outer face running on down as the deck's fascia, DECK_DEPTH_M below the kerb on the open span
  (EDGE_BEAM_M on the ground, into the batter); and the abutments' faces and the piers;
- a steel rail on posts along each parapet's top (`BRIDGE_<k>_RAIL`, material `rail`);
- the underside of the open span, flat across, in a darker concrete (`BRIDGE_<k>_U`, material `bridge_soffit`);
- the colliders `1WALL_BRIDGE_<k>L/R`, invisible, on the parapet's face from 0.3 m below to 1.0 m above the kerb;
- reflectors on posts on the parapet's top every REFLECTOR_SPACING_M (`FURNITURE_BRIDGE_<k>`, on the furniture's
  atlas and its retroreflective material, `core.furniture`), red on the left and white on the right.

A bridge whose open deck fails the checks on the built meshes (`faults`: the terrain above its underside, a gap in a
parapet's collider) is built again on the ground with its parapets, as a side road's stub is left out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import crossing_roads, decks, mesh, stone_arches, timber_bridges
from mapcreator.core.scene import LocalFrame, Mesh

FORMAT_VERSION = 1

OPEN_GAP_M = 1.5  # a tagged bridge whose gap reaches this is an open deck where it does (Q2)
PIER_GAP_M = 2.0  # piers only where the gap is over this (Q2)
PIER_SPAN_M = 25.0  # about one pier every this many metres: a guess at a typical beam span (Q2)
MIN_OPEN_M = 6.0  # an open span shorter than this is built on the ground
END_ROWS = 2  # an open span starts and ends at least this many rows from the road's ends
MOUTH_CLEAR_M = 3.0  # and this far from any side road's mouth
MASONRY_CLEAR_M = 1.0  # a masonry bridge's from one: its arches need the length (Red Bridge's by the Esplanade)
KERB_M = 1.0  # the kerb and footway strip, from the road's edge to the parapet's face (Q5)
KERB_RISE_M = 0.1  # its outer edge stands this far above the road's edge: a footway, ramped so a car isn't snagged
PARAPET_W = crossing_roads.PARAPET_W  # the concrete barrier's thickness (the generic style's, `core.decks`)
PARAPET_H = crossing_roads.PARAPET_H  # its height above the kerb
# The steel rail's bottom and top above the kerb, its width, and its posts: the generic style's (`core.decks`, from
# `core.crossing_roads`): about 1.1 m overall, an estimate from common practice.
RAIL = (crossing_roads.RAIL_TOP - crossing_roads.RAIL_SIZE, crossing_roads.RAIL_TOP)
RAIL_W = decks.BARRIER_RAIL[0]
RAIL_POST_W = decks.BARRIER_POST_W
RAIL_POST_SPACING_M = decks.BARRIER_POST_M
RAIL_STRIDE = 2  # the rail has a point every this many rows: a 2 m chord is within 5 mm of a 100 m bend
DECK_DEPTH_M = crossing_roads.DECK_DEPTH_M  # the fascia, from the kerb's top down to the underside (a beam deck)
EDGE_BEAM_M = 0.6  # on the ground the fascia reaches this far below the kerb, into the batter
CLEAR_M = 0.5  # the ground under an open deck stays at least this far below its underside
GUARD_M = 0.5  # and so does the ground this far beyond its fascia
BANK_OFF_M = 3.0  # a shoreline's terrain points this far off an open deck on coarse ground (`Decks.clear_of`)
ABUT_SET_M = 0.1  # an abutment's foot is this far into the span from its row
GROUND_STEP_M = 2.0  # points under an open deck: every this many metres along it
GROUND_ACROSS_M = 4.0  # and at most this far apart across it
GROUND_END_M = 1.0  # starting this far from each abutment (the terrain's lattice keeps 2.5 m from the footprint)
UNDER_CLEAR_OF_M = 1.5  # and this far from any other piece of ground under the deck (a road crossing under it)
UNDER_CLEAR_OF_TIGHT_M = 0.5  # or this far, on a second try at a deck the ground stood too near (`Decks.tighten`)
SHORTEN_OFF_M = 5.0  # a deck cut short stops this far from ground too near it (`Decks.shorten`)
COLLIDER = (-0.3, 1.0)  # the parapet's collider, below and above the kerb (as `roadside.COLLIDER`)
REFLECTOR_SPACING_M = 18.0  # a reflector on each parapet every this many metres (12-24 m, the research's 4a)
REFLECTOR_POST = (0.08, 0.04, 0.22)  # its post on the parapet's top: across, along, high
REFLECTOR_SIZE = (0.05, 0.12)  # each reflector: wide, high, its top 0.03 m below the post's
BATTER = 0.5  # a fill's side falls 1 m in 2 (Q2)
BATTER_PAD_M = 5.0  # the batter reaches this far along the road past a fill
BATTER_APPROACH_M = 30.0  # and this far past a bridge, whose approaches are usually embankments
BATTER_REACH_M = 40.0  # and at most this far from the centreline
BATTER_END_M = 5.0  # its ends fade into the ground over this far, but not at an open deck, whose abutment holds it
BATTER_ALONG_M = 2.0  # beside its nearest station, never further along the road than this (so not past its ends)
PIER_HEADSTOCK = (1.0, 1.2)  # a pier's headstock: deep (below the underside), along the road
PIER_EDGE_M = 1.5  # its columns stand at least this far in from the deck's edges
PIER_COLUMNS_WIDE_M = 12.0  # three columns under a deck at least this wide, else two
PIER_END_M = 3.0  # no pier within this of an abutment
PIER_BURY_M = 0.5  # a column's foot is this far below the lowest ground round it
CONCRETE_TILE_M = 2.0  # the concrete's texture repeats every this many metres
# On coarse ground (`assumed_gap`): a bridge's gap is assumed to be at least COARSE_DEPTH_M[0] + COARSE_DEPTH_M[1] x its
# length, at most COARSE_DEPTH_M[2] (a guess: about 3 m under a 10 m creek bridge, 4.5 m under a 40 m one, 6 m under a
# 75 m one, and no more than a tall river bridge's 8 m). It's that deep from where the ground, falling COARSE_BANK m a
# metre from ABUT_GAP_M under the road at each end (an abutment's foot as the open deck has it: the underside less
# CLEAR_M), reaches it.
COARSE_DEPTH_M = (2.5, 0.05, 8.0)
COARSE_BANK = 1 / 1.5  # a spill-through abutment's 1:1.5 bank
ABUT_GAP_M = DECK_DEPTH_M + CLEAR_M
COARSE_SHARE = 0.5  # a bridge is on coarse ground where more than this share of its stations aren't fine
HOLE_NEAR_M = 30.0  # a hole in the ground this near a deck tried again (`tighten`) is taken for its doing
UNDER_MATCH_M = 20.0  # a crossing under the route is on the bridge whose station is within this of its point
# A pier keeps this far off the edge of a road, railway or path crossing under the deck: stage 2b's PIER_CLEAR_M and the
# widest column's radius (`_pier`), so a column never stands on what runs under the route, drawn or not.
UNDER_PIER_CLEAR_M = crossing_roads.PIER_CLEAR_M + 1.0
UNDER_REACH_M = 60.0  # what crosses under is looked for this far along the route either side of its crossing
RAIL_HALF_M = 2.1  # a railway's ballast bed, half its base (`decks.BALLAST`)
PATH_HALF_M = 1.0  # a path's, where its class gives none (`rail_and_paths.PATH_WIDTH_M`)

KERB_MATERIAL = "kerb"  # the roundabout island's concrete kerb (`core.roundabouts`)
# One generic style (Q3): the bridges over the route's concrete, and its darker underside (`core.crossing_roads`, which
# registers both, with their KN5 values), since our vertices carry no baked shade.
MATERIAL = crossing_roads.CONCRETE
UNDERSIDE_MATERIAL = crossing_roads.SOFFIT
RAIL_MATERIAL = "rail"
COLLIDER_PREFIX = "1WALL_BRIDGE_"  # as `validate.BRIDGE_COLLIDER`
# A masonry bridge's meshes, by part (`core.stone_arches`), after `BRIDGE_<k>`.
STONE_MESH = {stone_arches.FACE: "", stone_arches.DRESSED: "_DRESSED", stone_arches.UNDER: "_U"}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) of each run of True, inclusive."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, bool).astype(int), [0]])))
    return list(zip(edges[::2].tolist(), (edges[1::2] - 1).tolist()))


# -- the plan ----------------------------------------------------------------------------------------------------------

def coarse_depth(length_m: float) -> float:
    """The gap assumed under a bridge this long on coarse ground (COARSE_DEPTH_M)."""
    base, per_m, most = COARSE_DEPTH_M
    return float(min(base + per_m * max(float(length_m), 0.0), most))


def assumed_gap(s: np.ndarray, i0: int, i1: int, depth: float) -> np.ndarray:
    """The gap assumed under a bridge on coarse ground at each of its stations i0..i1: ABUT_GAP_M at its ends, deepening
    at COARSE_BANK to `depth`."""
    s = np.asarray(s, float)
    d = np.minimum(s[i0:i1 + 1] - s[i0], s[i1] - s[i0:i1 + 1])
    return np.minimum(float(depth), ABUT_GAP_M + COARSE_BANK * d)


def coarse_bridges(c, under: np.ndarray | None = None) -> list[tuple[int, int]]:
    """The bridges (rows, as `plan` has them) on coarse ground: more than COARSE_SHARE of their stations not `fine`,
    and nothing crossing under them (`under`, a station mask). None without `fine` in `c` (a profile from before it)."""
    if "fine" not in c or "bridge" not in c:
        return []
    coarse = ~np.asarray(c["fine"], bool)
    out = []
    for i0, i1 in _runs(c["bridge"]):
        if i1 > i0 and coarse[i0:i1 + 1].mean() > COARSE_SHARE and (under is None or not under[i0:i1 + 1].any()):
            out.append((i0, i1))
    return out


def under_stations(c, crossings: list[dict]) -> np.ndarray:
    """Stations where a road, railway or path crosses under the route (`crossings.json` and `crossing_lines.json`'s
    records with `relation` "under"): each its point's nearest station, within UNDER_MATCH_M."""
    xy = np.asarray(c["xy"], float)
    out = np.zeros(len(xy), bool)
    out[[r["row"] for r in crossings if "row" in r]] = True
    pts = [r["xy"] for r in crossings if r.get("relation") == "under" and r.get("xy") is not None and "row" not in r]
    if pts and len(xy):
        d, i = cKDTree(xy).query(np.asarray(pts, float).reshape(-1, 2), distance_upper_bound=UNDER_MATCH_M)
        out[i[np.isfinite(d)]] = True
    return out


def own_meetings(s: np.ndarray, xy: np.ndarray, bridge: np.ndarray) -> list[tuple[np.ndarray, int, int]]:
    """Where the route's line comes round to one of its own bridges: the place, its station there on the ground, and the
    bridge's."""
    out = []
    for a, b in _runs(bridge):
        if b <= a:
            continue
        deck = shapely.LineString(xy[a:b + 1])
        round_m = np.abs(s - np.clip(s, s[a], s[b]))
        if np.hypot(*(xy[-1] - xy[0])) < 1.0:  # a lap: its last metres run on into its first
            round_m = np.minimum(round_m, np.minimum(s - s[0] + s[-1] - s[b], s[-1] - s + s[a] - s[0]))
        away = round_m > UNDER_REACH_M  # not the bridge's own approaches
        for i, j in _runs(away & ~bridge):
            if j <= i:
                continue
            for p in shapely.get_coordinates(shapely.intersection(deck, shapely.LineString(xy[i:j + 1]))):
                out.append((p, i + int(np.argmin(np.hypot(*(xy[i:j + 1] - p).T))),
                            a + int(np.argmin(np.hypot(*(xy[a:b + 1] - p).T)))))
    return out


def own_crossings(c, half: np.ndarray | float = 5.0) -> list[dict]:
    """Where the route comes round and passes under its own bridge, as a loop ramp does: records as `crossings.json`
    has for other roads under it, for `under_stations` and `pier_keep_out`, with the bridge's station there (`row`:
    the lower road's may be as near). `half`: the route's half-width."""
    s, xy, z = (np.asarray(c[k], float) for k in ("s", "xy", "z"))
    bridge = np.asarray(c["bridge"], bool) if "bridge" in c else np.zeros(len(s), bool)
    half = np.broadcast_to(np.asarray(half, float), s.shape)
    out = []
    for p, k, top in own_meetings(s, xy, bridge):
        if z[k] < z[top]:
            near = np.abs(s - s[k]) <= UNDER_REACH_M
            out.append({"relation": "under", "xy": p.tolist(), "row": top, "line": xy[near].tolist(),
                        "half_m": float(half[near].max())})
    return out


OWN_CUT_M = 4.0  # past the hump along the lower road: a deck's edge runs on at an angle to it
OWN_VERGE_M = 1.5  # the ground is level this far beside the lower road, then rises at BATTER
OWN_REACH_M = 15.0  # out to this far from its middle


class UnderOwnDecks:
    """A DEM that holds the route's own bridge over a lower part of the route as a hump (`centreline.npz`'s `under`), with
    the ground through it dug out: level with the lower road, then up a bank on either side, never above the DEM."""

    def __init__(self, dem, holes: list[tuple[shapely.Geometry, np.ndarray, np.ndarray, float]]):
        self._dem, self._holes = dem, holes

    @classmethod
    def of(cls, dem, c, half: np.ndarray | float):
        """`dem` itself where it holds no such bridge."""
        s, xy, z, under = (np.asarray(c[k]) for k in ("s", "xy", "z", "under"))
        half = np.broadcast_to(np.asarray(half, float), s.shape)
        holes = []
        for _, k, top in own_meetings(s, xy, np.asarray(c["bridge"], bool)):
            if not under[k] or z[k] >= z[top]:
                continue
            a, b = next((a, b) for a, b in _runs(under) if a <= k <= b)
            rows = (s >= s[a] - OWN_CUT_M) & (s <= s[b] + OWN_CUT_M)
            zone = shapely.LineString(xy[rows]).buffer(OWN_REACH_M, cap_style="flat")
            shapely.prepare(zone)
            holes.append((zone, xy[rows], z[rows], float(half[rows].max()) + OWN_VERGE_M))
        return cls(dem, holes) if holes else dem

    def __getattr__(self, name):
        return getattr(self._dem, name)

    def sample(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        h = np.array(self._dem.sample(x, y), dtype=float, copy=True)
        flat, points = h.reshape(-1), np.column_stack([x.reshape(-1), y.reshape(-1)])
        for zone, xy, z, level in self._holes:
            hit = np.flatnonzero(shapely.contains_xy(zone, points[:, 0], points[:, 1]))
            if len(hit):
                off, k = cKDTree(xy).query(points[hit])
                flat[hit] = np.fmin(flat[hit], z[k] + BATTER * np.maximum(off - level, 0.0))
        return flat.reshape(h.shape)


def _under_half(r: dict) -> float:
    """Half the width of a road, railway or path crossing under the route (a `crossings.json` or
    `crossing_lines.json` record): a road's by the route's rules (`section.width_from_tags`)."""
    if "half_m" in r:  # the route's own (`own_crossings`)
        return r["half_m"]
    from mapcreator.core import rail_and_paths
    from mapcreator.core import section as sec

    tags = {**(r.get("tags") or {}), "highway": r.get("highway") or (r.get("tags") or {}).get("highway")}
    if r.get("kind") == "railway":
        return RAIL_HALF_M
    if r.get("kind") == "path":
        return rail_and_paths.PATH_WIDTH_M.get(str(tags.get("highway")), 2 * PATH_HALF_M) / 2
    return sec.width_from_tags(tags)[0] / 2


def pier_keep_out(c, crossings: list[dict], half: float | np.ndarray = 10.0) -> list[tuple[float, float]]:
    """The stretches of the route (stations, from-to) where no pier of its own bridges may stand: wherever a road,
    railway or path crossing under it (`crossings.json` and `crossing_lines.json`'s records with `relation` "under",
    drawn or not: the other carriageway, a ramp beside it) runs within UNDER_PIER_CLEAR_M of a pier's columns. Each is
    its paved width and that clearance round its line, where it passes under the route's deck (`half` either side of
    the centreline, per station or one value), as stations along the route."""
    s = np.asarray(c["s"], float)
    xy = np.asarray(c["xy"], float)
    if len(s) < 2:
        return []
    half = np.broadcast_to(np.asarray(half, float), s.shape)
    hd = np.asarray(c["heading"], float)
    tree = cKDTree(xy)
    out = []
    for r in crossings:
        if r.get("relation") != "under" or r.get("xy") is None:
            continue
        line = (r.get("road") or {}).get("line") or r.get("line")
        if not line or len(line) < 2:
            continue
        i = r["row"] if "row" in r else tree.query(np.asarray(r["xy"], float))[1]
        near = np.flatnonzero(np.abs(s - s[int(i)]) <= UNDER_REACH_M)
        if len(near) < 2:
            continue
        lo, hi = int(near[0]), int(near[-1])
        nrm = np.column_stack([-np.sin(hd[lo:hi + 1]), np.cos(hd[lo:hi + 1])])
        width = (half[lo:hi + 1] + 1.0)[:, None]
        deck = shapely.Polygon(np.vstack([xy[lo:hi + 1] + nrm * width, (xy[lo:hi + 1] - nrm * width)[::-1]])).buffer(0)
        band = shapely.LineString(np.asarray(line, float)).buffer(_under_half(r) + UNDER_PIER_CLEAR_M)
        hit = shapely.intersection(deck, band)
        if hit.is_empty:
            continue
        pts = shapely.get_coordinates(shapely.segmentize(hit, 0.5))
        _, k = cKDTree(xy[lo:hi + 1]).query(pts)
        k = k + lo
        st = s[k] + ((pts - xy[k]) * np.column_stack([np.cos(hd[k]), np.sin(hd[k])])).sum(axis=1)
        out.append((round(float(st.min()), 2), round(float(st.max()), 2)))
    return sorted(out)


def rows(c) -> list[tuple[int, int]]:
    """The first and last station of each of the route's bridges, as `plan` has them."""
    return [(i0, i1) for i0, i1 in _runs(c["bridge"]) if i1 > i0] if "bridge" in c else []


def plan(c, *, mouths: dict[str, np.ndarray] | None = None, names: list[str] | None = None,
         under: np.ndarray | None = None, keep_out: list[tuple[float, float]] | None = None,
         masonry: dict[int, dict] | None = None, timber: dict[int, dict] | None = None) -> list[dict]:
    """The route's bridges, as bridges.json lists them (without the geometry `Decks.records` adds). `c` is the
    centreline (`centreline.npz`: s, bridge, z, z_raw, run, fine), `mouths` the side roads' mouths per side
    (`junctions.masks`), `names` each run's way name (or None), `under` the stations where something crosses under
    the route (`under_stations`). On coarse ground the gap is at least the assumed one (`assumed_gap`). `keep_out`:
    the stretches where no pier stands (`pier_keep_out`: over a road, railway or path crossing under the deck).
    `masonry`: the style of each bridge that's an old masonry arch one, by its first station (`stone_arches.styles`):
    its open span is as long as its published arches need, and it has `arches` in place of `piers_m`.
    `timber`: the same for the timber ones (`timber_bridges.styles`): their piers stand a girder log apart."""
    s = np.asarray(c["s"], float)
    n = len(s)
    if "bridge" not in c or not np.asarray(c["bridge"]).any():
        return []
    gap = np.nan_to_num(np.asarray(c["z"], float) - np.asarray(c["z_raw"], float), nan=np.inf)
    coarse = set(coarse_bridges(c, under))
    step = float(s[1] - s[0]) if n > 1 else 1.0

    def clear_of(metres):
        if mouths is None:
            return np.zeros(n, bool)
        return binary_dilation(mouths["L"] | mouths["R"], structure=np.ones(2 * int(metres / step) + 1))

    beam, stone = clear_of(MOUTH_CLEAR_M), clear_of(MASONRY_CLEAR_M)
    out = []
    for i0, i1 in rows(c):
        g = gap[i0:i1 + 1]
        finite = g[np.isfinite(g)]
        rec = {"id": len(out), "rows": [i0, i1], "from_m": round(float(s[i0]), 1), "to_m": round(float(s[i1]), 1),
               "length_m": round(float(s[i1] - s[i0]), 1),
               "gap_max_m": round(float(finite.max()), 2) if len(finite) else None,
               "look": "parapets", "open_rows": None, "piers_m": [], "assumed_gap_m": None}
        if names is not None and "run" in c:
            rec["name"] = names[int(np.asarray(c["run"])[i0])]
        if (i0, i1) in coarse:
            depth = coarse_depth(s[i1] - s[i0])
            rec["assumed_gap_m"] = round(depth, 2)
            g = np.fmax(g, assumed_gap(s, i0, i1, depth))
            gap[i0:i1 + 1] = g  # for the piers
        style = (masonry or {}).get(i0)
        if style is not None:
            rec["masonry"] = {k: style[k] for k in ("stone", "by", "name", "source") if k in style}
        wood = (timber or {}).get(i0) if style is None else None
        if wood is not None:
            rec["timber"] = wood
        deep = np.flatnonzero(g >= OPEN_GAP_M)
        if len(deep):
            a, b = i0 + int(deep[0]), i0 + int(deep[-1])
            if style is not None and style["spans_m"]:
                # Its published arches at their real size, about the middle of the gap, their ends in the banks.
                half = (stone_arches.total(style["spans_m"]) / 2 + stone_arches.END_M) / step
                mid = min(max((a + b) / 2, i0 + half), i1 - half) if i1 - i0 >= 2 * half else (i0 + i1) / 2
                a = min(a, max(int(math.floor(mid - half)), i0))
                b = max(b, min(int(math.ceil(mid + half)), i1))
            a, b = max(a, END_ROWS), min(b, n - 1 - END_ROWS)
            # Clear of side roads' mouths: the longest stretch between them.
            blocked = beam if style is None else stone
            free = [(p, q) for p, q in _runs(~blocked[a:b + 1])]
            if free:
                p, q = max(free, key=lambda pq: pq[1] - pq[0])
                a, b = a + p, a + q
                if s[b] - s[a] >= MIN_OPEN_M:
                    rec["look"], rec["open_rows"] = "open", [int(a), int(b)]
                    placed = stone_arches.arches(style, s, gap, a, b, keep_out or []) if style is not None else None
                    if placed:
                        rec["arches"] = placed
                    else:
                        rec["piers_m"] = _piers(s, gap, a, b, keep_out or [], *(
                            (timber_bridges.SPAN_M, timber_bridges.PIER_GAP_M) if wood is not None else ()))
                        rec.pop("masonry", None)  # no pier would clear what runs under it: a beam deck after all
        out.append(rec)
    return out


def _piers(s: np.ndarray, gap: np.ndarray, a: int, b: int, keep_out: list[tuple[float, float]] = (),
           span_m: float = PIER_SPAN_M, gap_m: float = PIER_GAP_M) -> list[float]:
    """The piers' stations in the open span from row a to b: about every `span_m` where the gap is over `gap_m`.
    A pier that would stand in a `keep_out` stretch (over a road, railway or path crossing under the deck) moves to
    the nearest station clear of them within half a span's length, keeping PIER_END_M from the abutments and from
    its neighbours; with none, it isn't built and the span stays long."""
    length = float(s[b] - s[a])
    if length <= span_m or np.nanmax(gap[a:b + 1]) <= gap_m:
        return []
    parts = max(int(round(length / span_m)), 2)
    blocked = np.zeros(len(s), bool)
    for lo, hi in keep_out:
        blocked |= (s >= lo) & (s <= hi)
    out = []
    for k in range(1, parts):
        at = float(s[a]) + length * k / parts
        i = int(np.clip(np.searchsorted(s, at), a, b))
        if blocked[i]:
            reach = length / parts / 2
            free = [j for j in range(a, b + 1) if not blocked[j] and abs(s[j] - at) <= reach]
            if not free:
                continue
            i = min(free, key=lambda j: (abs(s[j] - at), j))
        if gap[i] > gap_m and s[i] - s[a] >= PIER_END_M and s[b] - s[i] >= PIER_END_M \
                and all(abs(s[i] - p) >= PIER_END_M for p in out):
            out.append(round(float(s[i]), 1))
    return out


def masks(bridges: list[dict], n: int, mouths: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Where a parapet (and the kerb strip under it) stands on each side ("L", "R"), station by station: every bridge's
    rows, less side roads' mouths on that side."""
    out = {"L": np.zeros(n, bool), "R": np.zeros(n, bool)}
    for b in bridges:
        i0, i1 = b["rows"]
        for side in "LR":
            out[side][i0:i1 + 1] = True
    if mouths is not None:
        out = {side: m & ~np.asarray(mouths[side], bool) for side, m in out.items()}
    return out


def open_rows(bridges: list[dict], n: int) -> np.ndarray:
    """Stations strictly inside an open span: no ground under the deck there, so no batter."""
    out = np.zeros(n, bool)
    for b in bridges:
        if b["open_rows"] is not None:
            a, bb = b["open_rows"]
            out[a + 1:bb] = True
    return out


def interior(mask: np.ndarray) -> np.ndarray:
    """A run mask less each run's first and last station: where a parapet takes over from a guard rail, the two share
    their end station, so the collision line has no gap."""
    out = np.asarray(mask, bool).copy()
    for i0, i1 in _runs(out):
        out[i0] = out[i1] = False
    return out


def layout_intervals(bridges: list[dict], s: np.ndarray, reverse: bool) -> list[tuple[float, float]]:
    """Each bridge's kerb strip as (from, to) metres from a layout's start, for its timing gates' ends
    (`layout.logic_dummies(kerbs=)`)."""
    s = np.asarray(s, float)
    out = []
    for b in bridges:
        i0, i1 = b["rows"]
        a, bb = float(s[i0] - s[0]), float(s[i1] - s[0])
        out.append((float(s[-1] - s[0]) - bb, float(s[-1] - s[0]) - a) if reverse else (a, bb))
    return sorted(out)


# -- the ground --------------------------------------------------------------------------------------------------------

def _normals(heading: np.ndarray) -> np.ndarray:
    return np.column_stack([-np.sin(heading), np.cos(heading)])


def batter_rows(c, bridges: list[dict]) -> np.ndarray:
    """Stations whose ground beside the road takes a 1:2 batter: untagged fills (`filled`, less bridges, tunnels and
    the humps under crossing roads; and `mended`) padded by BATTER_PAD_M, and bridges' closed stretches and approaches, padded by
    BATTER_APPROACH_M; never inside an open span. Where the road isn't above the ground, a batter changes nothing."""
    s = np.asarray(c["s"], float)
    n = len(s)
    step = float(s[1] - s[0]) if n > 1 else 1.0

    def padded(mask, metres):
        if not mask.any():
            return mask
        return binary_dilation(mask, structure=np.ones(2 * max(int(round(metres / step)), 1) + 1))

    fill = np.asarray(c["filled"], bool).copy() if "filled" in c else np.zeros(n, bool)
    for key in ("bridge", "tunnel", "under"):
        if key in c:
            fill &= ~np.asarray(c[key], bool)
    if "mended" in c:  # the road was moved off ground it couldn't follow (`profile.mend`): often up, on a fill
        fill |= np.asarray(c["mended"], bool)
    deck = np.zeros(n, bool)
    for b in bridges:
        i0, i1 = b["rows"]
        deck[i0:i1 + 1] = True
    return (padded(fill, BATTER_PAD_M) | padded(deck, BATTER_APPROACH_M)) & ~open_rows(bridges, n)


def _batter_share(s: np.ndarray, rows: np.ndarray, held: np.ndarray | None) -> np.ndarray:
    """How much of the batter stands at each of `rows` (0 to 1): all of it but over the last BATTER_END_M of a run,
    where it fades out. Not where the run ends at `held` stations or at the route's end."""
    on = rows if held is None else rows | held
    if on.all():
        return np.ones(len(rows))
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    return np.clip(distance_transform_edt(on) * step / (BATTER_END_M + step), 0.0, 1.0)


def embanked(sample, c, sec, rows: np.ndarray, kerb: dict[str, np.ndarray] | None = None,
             held: np.ndarray | None = None):
    """`sample` (a DEM sampler) with the ground beside the road on `rows` raised to a 1:2 batter from the verge's
    edge: `max(ground, verge - BATTER x distance past the verge's edge)`, out to BATTER_REACH_M from the centreline.
    Where the ground falls away so far that the batter would still stand over it there (a gully down a steep hillside),
    it falls evenly to the ground at that reach instead, so it never ends in a cliff. Nor along the road: it fades out
    over BATTER_END_M (`_batter_share`), but for where it ends at a station of `held`, the open decks. `kerb`: where
    the verge is a bridge's kerb strip, per side (its edge KERB_M out, KERB_RISE_M up). `sample` itself where `rows`
    is empty."""
    rows = np.asarray(rows, bool)
    if not rows.any():
        return sample
    xy = np.asarray(c["xy"], float)
    nrm = _normals(np.asarray(c["heading"], float))
    z = np.asarray(c["z"], float)
    tree = cKDTree(xy)
    share = _batter_share(np.asarray(c["s"], float), rows, held)
    edge = {}
    for side, half, slope in (("L", sec["half_left"], sec["slope_left"]), ("R", sec["half_right"], sec["slope_right"])):
        half, slope = np.asarray(half, float), np.asarray(slope, float)
        edge_h = z - slope * half
        out, h = half + mesh.VERGE_M, edge_h - mesh.VERGE_M * mesh.VERGE_FALL
        if kerb is not None:
            k = np.asarray(kerb[side], bool)
            out, h = np.where(k, half + KERB_M, out), np.where(k, edge_h + KERB_RISE_M, h)
        fall = np.full(len(xy), BATTER)
        at = xy[rows] + nrm[rows] * (BATTER_REACH_M if side == "L" else -BATTER_REACH_M)
        foot = np.asarray(sample(at[:, 0], at[:, 1]), float)
        fall[rows] = np.fmax(BATTER, (h[rows] - foot) / np.maximum(BATTER_REACH_M - out[rows], 1.0))
        edge[side] = (out, h, fall)

    def raised(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        h = np.array(sample(x, y), dtype=float, copy=True)
        pts = np.column_stack([x.ravel(), y.ravel()])
        d, i = tree.query(pts, distance_upper_bound=BATTER_REACH_M, workers=cpus.count())
        near = np.isfinite(d)
        near[near] = rows[i[near]]
        if not near.any():
            return h
        k = i[near]
        lateral = ((pts[near] - xy[k]) * nrm[k]).sum(axis=1)
        # Beside the road only: past either end of the route the nearest station is its last, straight behind.
        along = np.abs(((pts[near] - xy[k]) * nrm[k][:, ::-1] * [1.0, -1.0]).sum(axis=1))
        beside = along <= BATTER_ALONG_M
        near[np.flatnonzero(near)[~beside]] = False
        k, lateral = k[beside], lateral[beside]
        if not len(k):
            return h
        left = lateral > 0
        out = np.where(left, edge["L"][0][k], edge["R"][0][k])
        top = np.where(left, edge["L"][1][k], edge["R"][1][k])
        fall = np.where(left, edge["L"][2][k], edge["R"][2][k])
        batter = top - fall * np.maximum(np.abs(lateral) - out, 0.0)
        flat = h.reshape(-1)
        flat[near] = np.fmax(flat[near], np.where(np.isfinite(flat[near]),
                                                  flat[near] + share[k] * (batter - flat[near]), batter))
        return flat.reshape(h.shape)

    return raised


def carved(sample, c, sec, bridges: list[dict]):
    """`sample` (a DEM sampler) with the ground under and beside each open span on coarse ground (a bridge with an
    `assumed_gap_m`) at most its assumed gap (`assumed_gap`) below the road: down to it under the deck and GUARD_M
    beyond its fascias, then rising at BATTER to meet the ground, out to BATTER_REACH_M from the centreline. Only
    beside the open span's inner stations, so its abutments' rows keep their ground. `sample` itself where no bridge
    has one. The scenery stage stands its trees on this too."""
    spans = [b for b in bridges if b.get("assumed_gap_m") and b.get("open_rows")]
    if not spans:
        return sample
    s = np.asarray(c["s"], float)
    xy = np.asarray(c["xy"], float)
    z = np.asarray(c["z"], float)
    n = len(s)
    floor = np.full(n, np.nan)
    for b in spans:
        i0, i1 = b["rows"]
        a, bb = b["open_rows"]
        g = assumed_gap(s, i0, i1, float(b["assumed_gap_m"]))
        floor[a + 1:bb] = z[a + 1:bb] - g[a + 1 - i0:bb - i0]
    inside = np.isfinite(floor)
    if not inside.any():
        return sample
    beyond = KERB_M + PARAPET_W + GUARD_M
    edge = {"L": np.asarray(sec["half_left"], float) + beyond, "R": np.asarray(sec["half_right"], float) + beyond}
    nrm = _normals(np.asarray(c["heading"], float))
    tree = cKDTree(xy)

    def lowered(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        h = np.array(sample(x, y), dtype=float, copy=True)
        pts = np.column_stack([x.ravel(), y.ravel()])
        d, i = tree.query(pts, distance_upper_bound=BATTER_REACH_M, workers=cpus.count())
        near = np.isfinite(d)
        near[near] = inside[i[near]]
        if not near.any():
            return h
        k = i[near]
        lateral = ((pts[near] - xy[k]) * nrm[k]).sum(axis=1)
        out = np.where(lateral > 0, edge["L"][k], edge["R"][k])
        bowl = floor[k] + BATTER * np.maximum(np.abs(lateral) - out, 0.0)
        flat = h.reshape(-1)
        flat[near] = np.fmin(flat[near], bowl)
        return flat.reshape(h.shape)

    return lowered


def under_decks(sample, decks: list[tuple[shapely.Geometry, object]], inside=None):
    """`sample` with the ground inside each deck's zone (polygon, and the highest the ground may stand at given points,
    a function of an (m, 2) array) kept at or below that height; there from `inside` instead, where given (the
    ground without the batters, which belong to the embankment beside the abutment, not under the deck)."""
    if not decks:
        return sample
    for zone, _ in decks:
        shapely.prepare(zone)

    def capped(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        h = np.array(sample(x, y), dtype=float, copy=True)
        flat, xs, ys = h.reshape(-1), x.reshape(-1), y.reshape(-1)
        for zone, cap_at in decks:
            hit = shapely.contains_xy(zone, xs, ys)
            if hit.any():
                below = flat[hit] if inside is None else np.asarray(inside(xs[hit], ys[hit]), dtype=float)
                flat[hit] = np.fmin(below, cap_at(np.column_stack([xs[hit], ys[hit]])))
        return flat.reshape(h.shape)

    return capped


# -- the decks ---------------------------------------------------------------------------------------------------------

@dataclass
class _Span:
    """An open span as built: its bridge, its rows, and the geometry the terrain and the meshes share."""

    bridge: dict
    a: int
    b: int
    top: np.ndarray  # (rows, 2) the kerb's top each side, L and R, per row a..b
    cap: np.ndarray  # (rows,) the highest the ground may stand under the deck, per row a..b
    zone: shapely.Geometry  # where the ground is capped: the deck's plan and GUARD_M beyond
    feet: dict = field(default_factory=dict)  # row -> (points (m, 2), heights (m,)): the abutments' feet

    @property
    def held(self) -> np.ndarray:
        """`cap` held to the lowest of each row's and its neighbours' (`Decks.cap_at` interpolates it between rows).
        The checks read the underside at the row nearest each point; between rows k and k+1 this stays under both rows'
        caps, so the ground interpolated there is CLEAR_M under whichever the checks read, on a grade too."""
        out = self.cap.copy()
        out[1:] = np.minimum(out[1:], self.cap[:-1])
        out[:-1] = np.minimum(out[:-1], self.cap[1:])
        return out


class Decks:
    """The route's bridges for one build: the plan (`plan`), and what the ribbon, the terrain and the meshes need.

    Use in the mesh stage's order: `verges` and `embanked` for the ribbon; then `footprint` (the open spans and the
    abutments' faces, for water and terrain); `ground` over the water-lowered DEM; `footprint_points` (the abutments'
    feet and the points under the decks, which need that ground); then `cut` and `kerb` for the road's meshes, and
    `meshes` for the structure."""

    def __init__(self, bridges: list[dict], c, sec, mouths: dict[str, np.ndarray] | None = None):
        self.bridges = bridges
        self.c, self.sec = c, sec
        self.n = len(c["s"])
        self.parapet = masks(bridges, self.n, mouths)
        self.batter = batter_rows(c, bridges)
        self.spans: list[_Span] = []
        self._rb: mesh.Ribbon | None = None
        self._abutments: list[np.ndarray] = []  # the abutments' faces in plan, as `footprint` added them to `patches`
        self.stats: dict = {}
        self.tight: set[int] = set()  # the bridges (by id) whose ground is held closer (`tighten`)
        self.short: set[int] = set()  # and those whose open span is cut short (`shorten`)

    def __bool__(self) -> bool:
        """Anything to build: a bridge, or a fill to batter."""
        return bool(self.bridges) or bool(self.batter.any())

    def tighten(self, faults: dict[int, list[str]]) -> bool:
        """Hold the ground more closely beside the open decks in `faults` (by id) that it stands too near, for a second
        try before they're built on the ground (`close`): no shoreline point beside them (`clear_of`), on fine ground
        too, and the points under them right up to a road crossing below (UNDER_CLEAR_OF_TIGHT_M). Returns whether
        there's any to try again; a deck with any other fault isn't."""
        again = {k for k, found in faults.items() if found == ["ground_above"]} - self.tight
        self.tight |= again
        return bool(again)

    def shorten(self, faults: dict[int, list[str]], near: dict[int, np.ndarray]) -> bool:
        """Cut short the open decks in `faults` (by id) that the ground still stands too near after `tighten`. Each
        keeps its longest stretch at least SHORTEN_OFF_M clear of those places (`near`, the open span's rows by id:
        `ground_near`), and only the rest is built on the ground: one spot under a long viaduct used to bring all of it
        down. Returns whether any was. A deck isn't cut short if it has another fault, has arches (they're placed for
        the whole span), would have no stretch of MIN_OPEN_M left, or was cut short before."""
        s = np.asarray(self.c["s"], float)
        done = False
        for b in self.bridges:
            k = b["id"]
            if faults.get(k) != ["ground_above"] or k not in near or k in self.short or b.get("arches"):
                continue
            a, bb = b["open_rows"]
            at = s[a + np.asarray(near[k], int)]
            clear = np.abs(s[a:bb + 1, None] - at[None, :]).min(axis=1) >= SHORTEN_OFF_M
            free = [(a + p, a + q) for p, q in _runs(clear) if s[a + q] - s[a + p] >= MIN_OPEN_M]
            if not free:
                continue
            p, q = max(free, key=lambda pq: pq[1] - pq[0])
            b.update(open_rows=[int(p), int(q)], cut_short_from=[int(a), int(bb)],
                     piers_m=[m for m in b["piers_m"] if s[p] + PIER_END_M <= m <= s[q] - PIER_END_M])
            self.short.add(k)
            done = True
        if done:
            self.batter = batter_rows(self.c, self.bridges)
        return done

    def close(self, faults: dict[int, list[str]]) -> None:
        """Build the bridges in `faults` (by id) on the ground with their parapets, saying why (`on_ground`)."""
        for b in self.bridges:
            if b["id"] in faults:
                b.update(look="parapets", open_rows=None, piers_m=[], on_ground=list(faults[b["id"]]))
                b.pop("arches", None)
                b.pop("cut_short_from", None)
        self.batter = batter_rows(self.c, self.bridges)

    # The ribbon.
    def verges(self) -> dict:
        """`mesh.build_ribbon`'s `verge_l`/`verge_r`: the kerb strip on each side where a parapet stands."""
        out = {}
        for side in "LR":
            width = np.where(self.parapet[side], KERB_M, np.nan)
            out[f"verge_{side.lower()}"] = (width, np.full(self.n, KERB_RISE_M))
        return out

    def embanked(self, sample):
        """The DEM sampler with 1:2 batters on fills and bridges' closed stretches (`embanked`)."""
        return embanked(sample, self.c, self.sec, self.batter, self.parapet, open_rows(self.bridges, self.n))

    def kerb(self) -> dict[str, np.ndarray]:
        """`mesh.ribbon_meshes(kerb=)`: the quads whose verge is the kerb strip, per side."""
        return {side: m[:-1] & m[1:] for side, m in self.parapet.items()}

    def cut(self, cut: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
        """`cut` (the side roads' and rings', or None) with the open spans' quads: no verge or skirt there."""
        if not self.spans:
            return cut
        span = mesh.span_quads(self.n, [(sp.a, sp.b) for sp in self.spans])
        base = cut or {"L": np.zeros(self.n - 1, bool), "R": np.zeros(self.n - 1, bool)}
        return {k: np.asarray(base[k], bool) | span for k in "LR"}

    # The terrain.
    def footprint(self, rb: mesh.Ribbon, extra: mesh.Footprint | None) -> mesh.Footprint | None:
        """`extra` (the stubs' and rings' footprint, or None) with each open span out of it (`Footprint.spans`) and
        its abutments' faces in it (`patches`)."""
        self._rb = rb
        self.spans = []
        self._abutments = []
        for b in self.bridges:
            if b["open_rows"] is None:
                continue
            a, bb = b["open_rows"]
            self.spans.append(self._span(rb, b, a, bb))
        if not self.spans:
            return extra
        base = extra if extra is not None else mesh.Footprint(
            {"L": np.zeros(self.n - 1, bool), "R": np.zeros(self.n - 1, bool)}, [], [], [])
        c0, c1 = rb.road_cols.start, rb.road_cols.stop
        patches = []
        for sp in self.spans:
            for row in (sp.a, sp.b):
                top, foot = self._abutment_plan(rb, sp, row)
                patches.append(np.vstack([top, foot[::-1]]))
        self._abutments = patches
        return replace(base, spans=list(base.spans or []) + [(sp.a, sp.b, c0, c1) for sp in self.spans],
                       patches=list(base.patches) + patches)

    def _span(self, rb: mesh.Ribbon, b: dict, a: int, bb: int) -> _Span:
        k0, k1 = rb.road_cols.start - 1, rb.road_cols.stop  # the kerb's outer columns, L and R
        rows = slice(a, bb + 1)
        top = np.column_stack([rb.h[rows, k0], rb.h[rows, k1]])
        cap = top.min(axis=1) - DECK_DEPTH_M - CLEAR_M
        outline = np.vstack([self._outer(rb, "L", GUARD_M)[rows], self._outer(rb, "R", GUARD_M)[rows][::-1]])
        zone = shapely.Polygon(outline).buffer(0.05)
        return _Span(b, a, bb, top, cap, zone)

    def _outer(self, rb: mesh.Ribbon, side: str, beyond: float = 0.0) -> np.ndarray:
        """Each row's point on the parapet's outer face (the fascia), `beyond` further out, on `side`."""
        k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
        e = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
        base = np.column_stack([rb.e[:, k], rb.n[:, k]])
        out = base - np.column_stack([rb.e[:, e], rb.n[:, e]])
        out /= np.maximum(np.hypot(out[:, 0], out[:, 1]), 1e-9)[:, None]
        return base + out * (PARAPET_W + beyond)

    def _abutment_plan(self, rb: mesh.Ribbon, sp: _Span, row: int) -> tuple[np.ndarray, np.ndarray]:
        """An abutment's face in plan: its top, the row's vertices from the kerb's outer edge on the left to that on
        the right; and its foot, the road's vertices moved ABUT_SET_M into the span."""
        c0, c1 = rb.road_cols.start, rb.road_cols.stop
        top = np.column_stack([rb.e[row, c0 - 1:c1 + 1], rb.n[row, c0 - 1:c1 + 1]])
        h = float(self.c["heading"][row])
        t = np.array([math.cos(h), math.sin(h)]) * (1.0 if row == sp.a else -1.0)
        foot = np.column_stack([rb.e[row, c0:c1], rb.n[row, c0:c1]]) + t * ABUT_SET_M
        return top, foot

    def ground(self, sample):
        """The terrain's sampler: `sample` (the DEM, lowered under water), carved under open spans on coarse ground
        (`carved`), with the batters, and kept CLEAR_M under each open deck's underside."""
        sample = carved(sample, self.c, self.sec, self.bridges)
        raised = self.embanked(sample)
        if not self.spans:
            return raised
        return under_decks(raised, self._zones(), inside=sample)

    def capped(self, sample):
        """`sample` kept CLEAR_M under each open deck's underside, and nothing else: the ground a road crossing under
        the route stands its skirt on (`core.crossing_roads`). With ground classes that skirt is folded into the
        terrain, and from the DEM alone it could stand under the deck's edge within CLEAR_M of its underside, or over
        it, where the terrain round it is kept clear."""
        if not self.spans:
            return sample
        return under_decks(sample, self._zones())

    def _zones(self) -> list:
        return [(sp.zone, lambda pts, sp=sp: self.cap_at(sp, pts)) for sp in self.spans]

    def cap_at(self, sp: _Span, pts: np.ndarray) -> np.ndarray:
        """The highest the ground may stand at each point (m, 2) under `sp`: its rows' caps held to their neighbours'
        (`_Span.held`), interpolated at the point's station along the deck (its nearest row's, plus the way along its
        heading), so the ground between two rows follows the line between their caps, not a step at half way."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        if not len(pts):
            return np.zeros(0)
        rows = slice(sp.a, sp.b + 1)
        xy, s, hd = (np.asarray(self.c[k], float)[rows] for k in ("xy", "s", "heading"))
        _, i = cKDTree(xy).query(pts)
        along = (pts[:, 0] - xy[i, 0]) * np.cos(hd[i]) + (pts[:, 1] - xy[i, 1]) * np.sin(hd[i])
        return np.interp(np.clip(s[i] + along, s[0], s[-1]), s, sp.held)

    def hold(self, rb: mesh.Ribbon) -> int:
        """Lower, in place, another road's ribbon's ground (`rb`: a road crossing under the route,
        `core.crossing_roads`) wherever it reaches under an open deck: every verge and skirt vertex of a quad that
        overlaps a deck's zone is held to that deck's cap (`cap_at`), those just outside the zone too, so none of its
        triangles reaches into the deck's plan from a vertex left on the DEM beside it. The road's own vertices are
        never moved: a road standing within CLEAR_M of the underside is a real conflict, for the checks to find.
        Returns how many were lowered."""
        if not self.spans:
            return 0
        rows, cols = rb.e.shape
        if rows < 2 or cols < 2:
            return 0
        quads = np.stack([np.stack([rb.e[r0:r1, c0:c1], rb.n[r0:r1, c0:c1]], axis=-1)
                          for r0, r1, c0, c1 in ((0, -1, 0, -1), (0, -1, 1, None), (1, None, 1, None),
                                                 (1, None, 0, -1))], axis=2)  # (rows-1, cols-1, 4, 2)
        lo, hi = quads.min(axis=2), quads.max(axis=2)
        road = np.zeros(cols, bool)
        road[rb.road_cols] = True
        lowered = 0
        for sp in self.spans:
            x0, y0, x1, y1 = sp.zone.bounds
            near = (lo[..., 0] <= x1) & (hi[..., 0] >= x0) & (lo[..., 1] <= y1) & (hi[..., 1] >= y0)
            if not near.any():
                continue
            qi, qj = np.nonzero(near)
            touch = shapely.intersects(sp.zone, shapely.polygons(quads[qi, qj]))
            if not touch.any():
                continue
            mark = np.zeros((rows, cols), bool)
            for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                mark[qi[touch] + dr, qj[touch] + dc] = True
            mark &= ~road[None, :]
            r, k = np.nonzero(mark)
            cap = self.cap_at(sp, np.column_stack([rb.e[r, k], rb.n[r, k]]))
            over = rb.h[r, k] > cap
            rb.h[r[over], k[over]] = cap[over]
            lowered += int(over.sum())
        return lowered

    def clear_of(self, pts: np.ndarray, only_tight: bool = False) -> np.ndarray:
        """The points (n, 2) that aren't under an open deck or within BANK_OFF_M of its zone: a shoreline's point just
        beside a deck draws a triangle up into it. `only_tight`: only the decks being tried again (`tighten`)."""
        for sp in self.spans if len(pts) else ():
            if only_tight and sp.bridge["id"] not in self.tight:
                continue
            pts = pts[~shapely.dwithin(sp.zone, shapely.points(pts), BANK_OFF_M)]
        return pts

    def footprint_points(self, fp: mesh.Footprint | None, ground) -> mesh.Footprint | None:
        """`fp` with the abutments' feet and the points under each open deck (`edges`), their heights from `ground`
        (the terrain's own sampler, `ground`)."""
        if not self.spans or fp is None:
            return fp
        rb = self._rb
        edges = []
        # Other pieces of ground (a road drawn under the deck, `core.crossing_roads`; a side road's stub) keep the points
        # under the deck off them: a point inside one would join a triangle reaching across it, dropped, leaving a hole.
        # Not the decks' own abutments' faces: `_under` already keeps GROUND_END_M off them, and kept off by
        # UNDER_CLEAR_OF_M too, the points nearest each abutment went, so the terrain's triangles from its outer corners,
        # at the deck's level, reached in past the checks' first metre, within BRIDGE_GROUND_CLEAR_M of the underside.
        own = self._abutments
        pieces = [shapely.Polygon(np.column_stack([r.e[i, k], r.n[i, k]])) for r in fp.ribbons
                  for i, k in [mesh._outline_index(r)]] + [shapely.Polygon(ring) for ring in fp.patches
                                                           if not any(ring is p for p in own)]
        own_road = mesh.under_own_decks(rb, fp.spans)  # the route's, where it passes under its own deck
        if not own_road.is_empty:
            pieces.append(own_road)
        taken = shapely.unary_union([g.buffer(0) for g in pieces]) if pieces else None
        blocked = taken.buffer(UNDER_CLEAR_OF_M) if pieces else None
        if blocked is not None:
            shapely.prepare(blocked)
        for sp in self.spans:
            for row in (sp.a, sp.b):
                _, foot = self._abutment_plan(rb, sp, row)
                cap = self.cap_at(sp, foot)
                h = np.fmin(np.asarray(ground(foot[:, 0], foot[:, 1]), float), cap)
                h = np.where(np.isfinite(h), h, cap)
                sp.feet[row] = (foot, h)
                edges.append((foot, h))
            pts = self._under(rb, sp)
            if len(pts) and blocked is not None:
                off = taken.buffer(UNDER_CLEAR_OF_TIGHT_M) if sp.bridge["id"] in self.tight else blocked
                pts = pts[~shapely.contains_xy(off, pts[:, 0], pts[:, 1])]
            if len(pts):
                h = np.asarray(ground(pts[:, 0], pts[:, 1]), float)
                cap = self.cap_at(sp, pts)
                edges.append((pts, np.where(np.isfinite(h), np.fmin(h, cap), cap)))
        return replace(fp, edges=list(fp.edges) + edges)

    def _nearest_rows(self, sp: _Span, pts: np.ndarray) -> np.ndarray:
        xy = np.asarray(self.c["xy"], float)
        _, i = cKDTree(xy[sp.a:sp.b + 1]).query(pts)
        return sp.a + i

    def _under(self, rb: mesh.Ribbon, sp: _Span) -> np.ndarray:
        """Points under an open deck and along its edges, GUARD_M beyond its fascias: every GROUND_STEP_M along it
        from GROUND_END_M past each abutment, and at most GROUND_ACROSS_M apart across it."""
        s = np.asarray(self.c["s"], float)
        lo, hi = s[sp.a] + GROUND_END_M, s[sp.b] - GROUND_END_M
        if hi < lo:
            return np.zeros((0, 2))
        stations = np.linspace(lo, hi, max(int(round((hi - lo) / GROUND_STEP_M)) + 1, 1))
        rows = np.unique(np.clip(np.searchsorted(s, stations), sp.a + 1, sp.b - 1))
        left, right = self._outer(rb, "L", GUARD_M)[rows], self._outer(rb, "R", GUARD_M)[rows]
        width = float(np.hypot(*(left - right).T).max())
        k = max(int(math.ceil(width / GROUND_ACROSS_M)), 1)
        f = np.linspace(0.0, 1.0, k + 1)
        return (left[:, None, :] * (1 - f)[None, :, None] + right[:, None, :] * f[None, :, None]).reshape(-1, 2)

    # The meshes.
    def meshes(self, rb: mesh.Ribbon, frame: LocalFrame, ground, cut: dict[str, np.ndarray] | None = None
               ) -> tuple[list[Mesh], dict]:
        """The bridges' meshes and a summary. `ground` stands the piers; `cut` (the side roads' and rings') keeps the
        kerb out of their mouths' quads."""
        out: list[Mesh] = []
        step = float(self.c["s"][1] - self.c["s"][0]) if self.n > 1 else 1.0
        stats = {"bridges": len(self.bridges), "open": len(self.spans), "piers": 0,
                 "batter_m": round(float(self.batter.sum() * step), 1),
                 "parapet_m": {side: round(float(m.sum()), 1) for side, m in self.parapet.items()}}
        spans = {sp.bridge["id"]: sp for sp in self.spans}
        kerb = self.kerb()
        if cut is not None:
            kerb = {k: kerb[k] & ~np.asarray(cut[k], bool) for k in "LR"}
        for b in self.bridges:
            k = b["id"]
            i0, i1 = b["rows"]
            sp = spans.get(k)
            concrete, under, steel, colliders = [], [], [], []
            stone = {part: [] for part in stone_arches.KN5} if b.get("masonry") else None
            wood = {part: [] for part in timber_bridges.MESH} if b.get("timber") else None
            for side in "LR":
                quads = np.zeros(self.n - 1, bool)
                quads[i0:i1] = kerb[side][i0:i1]
                for q0, q1 in _runs(quads):
                    out.append(_kerb_mesh(f"1ROAD_BK{k}{side}" + (f"_{q0}" if len(_runs(quads)) > 1 else ""),
                                          rb, side, q0, q1 + 1, frame,
                                          None if wood is None else np.asarray(self.c["s"], float)))
                rows = np.zeros(self.n, bool)
                rows[i0:i1 + 1] = self.parapet[side][i0:i1 + 1]
                for r0, r1 in _runs(rows):
                    if r1 <= r0:
                        continue
                    if stone is not None:
                        built, coll = self._stone_parapet(rb, side, r0, r1, sp)
                        for part, pieces in built.items():
                            stone[part] += pieces
                    elif wood is not None:
                        built, coll = self._timber_parapet(rb, side, r0, r1, sp)
                        for part, pieces in built.items():
                            wood[part] += pieces
                    else:
                        face, rail, coll = self._parapet(rb, side, r0, r1, sp)
                        concrete += face
                        steel += rail
                    colliders.append((f"{COLLIDER_PREFIX}{k}{side}" + (f"_{r0}" if len(_runs(rows)) > 1 else ""),
                                      coll))
            if sp is not None and stone is not None:
                left, right = self._fascias(rb, sp)
                for part, pieces in stone_arches.build(b["arches"], np.asarray(self.c["s"], float)[sp.a:sp.b + 1],
                                                       left, right, sp.top, ground).items():
                    stone[part] += pieces
                stone[stone_arches.FACE] += [self._abutment(rb, sp, row) for row in (sp.a, sp.b)]
                stats["arches"] = stats.get("arches", 0) + len(b["arches"])
            elif sp is not None and wood is not None:
                left, right = self._fascias(rb, sp, timber_bridges.KERB[0])
                for part, pieces in timber_bridges.build(np.asarray(self.c["s"], float)[sp.a:sp.b + 1], left, right,
                                                         sp.top, b["piers_m"], ground).items():
                    wood[part] += pieces
                wood[timber_bridges.DECK] += [self._abutment(rb, sp, row) for row in (sp.a, sp.b)]
                stats["piers"] += len(b["piers_m"])
            elif sp is not None:
                under.append(self._underside(rb, sp))
                for row in (sp.a, sp.b):
                    concrete.append(self._abutment(rb, sp, row))
                for at in b["piers_m"]:
                    concrete += self._pier(rb, sp, at, ground)
                    stats["piers"] += 1
            out += decks.meshes(f"BRIDGE_{k}", MATERIAL, concrete, frame)
            out += decks.meshes(f"BRIDGE_{k}_U", UNDERSIDE_MATERIAL, under, frame)
            out += decks.meshes(f"BRIDGE_{k}_RAIL", RAIL_MATERIAL, steel, frame)
            for part, pieces in (stone or {}).items():
                out += decks.meshes(f"BRIDGE_{k}{STONE_MESH[part]}", f"bridge_{b['masonry']['stone']}{part}", pieces,
                                    frame)
            for part, pieces in (wood or {}).items():
                out += decks.meshes(f"BRIDGE_{k}{timber_bridges.MESH[part]}", part, pieces, frame)
            for name, (line, base) in colliders:
                out.append(_collider(name, line, base, frame))
        stats["meshes"] = len(out)
        stats["vertices"] = int(sum(len(m.positions) for m in out))
        return out, stats

    def _parapet(self, rb: mesh.Ribbon, side: str, r0: int, r1: int, sp: _Span | None):
        """One run of parapet on `side`, rows r0..r1: its concrete (the generic barrier swept along the kerb's outer
        edge, `decks.sweep`, and the fascia under its outer face), its rail and posts, and its collider's line and
        base."""
        k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
        sign = 1.0 if side == "L" else -1.0  # the barrier stands outwards: to the left of the road on its left
        rows = np.arange(r0, r1 + 1)
        base = np.column_stack([rb.e[rows, k], rb.n[rows, k]])
        hb = rb.h[rows, k]
        depth = np.full(len(rows), EDGE_BEAM_M)
        if sp is not None:
            depth[(rows >= sp.a) & (rows <= sp.b)] = DECK_DEPTH_M
        s = np.asarray(self.c["s"], float)[rows]
        concrete = [decks.sweep(base, hb, [(sign * u, v) for u, v in decks.BARRIER_PROFILE])]
        # The fascia: the barrier's outer face carried on down below the kerb, the open span's deeper.
        outer = decks.offset(base, sign * PARAPET_W)
        _, left = decks.frames(base)
        out = np.column_stack([decks._unit(left) * sign, np.zeros(len(rows))])
        concrete.append(_face(np.column_stack([outer, hb]), np.column_stack([outer, hb - depth]), out, s,
                              (hb, hb - depth)))
        # The steel rail along the barrier's top, a point every RAIL_STRIDE rows (and the last), on posts.
        j = np.unique(np.append(np.arange(0, len(rows), RAIL_STRIDE), len(rows) - 1))
        mid, w = sign * PARAPET_W / 2, RAIL_W / 2
        steel = [decks.sweep(base[j], hb[j], ((mid - w, RAIL[0]), (mid + w, RAIL[0]), (mid + w, RAIL[1]),
                                               (mid - w, RAIL[1])))] if len(j) > 1 else []
        posts_line = decks.offset(base, mid)
        tangent, _ = decks.frames(base)
        length = s[-1] - s[0]
        count = max(int(round(length / RAIL_POST_SPACING_M)), 1)
        for at in np.linspace(s[0] + 0.2, s[-1] - 0.2, count + 1) if length > 0.5 else []:
            i = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
            steel.append(decks.box(posts_line[i], tangent[i], RAIL_POST_W, RAIL_POST_W, float(hb[i] + PARAPET_H),
                                   float(hb[i] + RAIL[0])))
        return concrete, steel, (base, hb)

    def _stone_parapet(self, rb: mesh.Ribbon, side: str, r0: int, r1: int, sp: _Span | None):
        """One run of a masonry bridge's parapet on `side`, rows r0..r1 (`stone_arches.parapet`), with the wall under
        it where the bridge isn't open (`stone_arches.build` has the rest); and its collider's line and base."""
        k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
        sign = 1.0 if side == "L" else -1.0
        rows = np.arange(r0, r1 + 1)
        base = np.column_stack([rb.e[rows, k], rb.n[rows, k]])
        hb = rb.h[rows, k]
        built = stone_arches.parapet(base, hb, sign, PARAPET_W)
        outer = decks.offset(base, sign * PARAPET_W)
        _, left = decks.frames(base)
        out = np.column_stack([decks._unit(left) * sign, np.zeros(len(rows))])
        s = np.asarray(self.c["s"], float)[rows]
        closed = np.ones(len(rows), bool) if sp is None else (rows <= sp.a) | (rows >= sp.b)
        for q0, q1 in _runs(closed):
            if q1 > q0:
                j = slice(q0, q1 + 1)
                built[stone_arches.FACE].append(_face(
                    np.column_stack([outer[j], hb[j]]), np.column_stack([outer[j], hb[j] - EDGE_BEAM_M]), out[j], s[j],
                    (hb[j], hb[j] - EDGE_BEAM_M)))
        return built, (base, hb)

    def _timber_parapet(self, rb: mesh.Ribbon, side: str, r0: int, r1: int, sp: _Span | None):
        """One run of a timber bridge's kerb and rails on `side`, rows r0..r1 (`timber_bridges.parapet`), with a
        plank face under it where the bridge isn't open; and its collider's line and base."""
        k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
        sign = 1.0 if side == "L" else -1.0
        rows = np.arange(r0, r1 + 1)
        base = np.column_stack([rb.e[rows, k], rb.n[rows, k]])
        hb = rb.h[rows, k]
        built = timber_bridges.parapet(base, hb, sign)
        outer = decks.offset(base, sign * timber_bridges.KERB[0])
        _, left = decks.frames(base)
        out = np.column_stack([decks._unit(left) * sign, np.zeros(len(rows))])
        s = np.asarray(self.c["s"], float)[rows]
        closed = np.ones(len(rows), bool) if sp is None else (rows <= sp.a) | (rows >= sp.b)
        built[timber_bridges.DECK] = [
            _face(np.column_stack([outer[j], hb[j]]), np.column_stack([outer[j], hb[j] - EDGE_BEAM_M]), out[j], s[j],
                  (hb[j], hb[j] - EDGE_BEAM_M))
            for j in (slice(q0, q1 + 1) for q0, q1 in _runs(closed) if q1 > q0)]
        return built, (base, hb)

    def _fascias(self, rb: mesh.Ribbon, sp: _Span, wide: float = PARAPET_W) -> tuple[np.ndarray, np.ndarray]:
        """The open span's outer faces, left and right, at each of its rows: the barriers' (`wide` across) carried on
        down, offset along the whole bridge's kerb lines, as its parapets are."""
        i0, i1 = sp.bridge["rows"]
        rows = np.arange(sp.a, sp.b + 1)
        return tuple(decks.offset(np.column_stack([rb.e[i0:i1 + 1, k], rb.n[i0:i1 + 1, k]]),
                                  sign * wide)[rows - i0]
                     for k, sign in ((rb.road_cols.start - 1, 1.0), (rb.road_cols.stop, -1.0)))

    def _underside(self, rb: mesh.Ribbon, sp: _Span):
        """The open span's underside, flat across between the fascias' feet (`_fascias`)."""
        rows = np.arange(sp.a, sp.b + 1)
        left, right = self._fascias(rb, sp)
        hl, hr = sp.top[:, 0] - DECK_DEPTH_M, sp.top[:, 1] - DECK_DEPTH_M
        s = np.asarray(self.c["s"], float)[rows]
        down = np.tile([0.0, 0.0, -1.0], (len(rows), 1))
        return _face(np.column_stack([left, hl]), np.column_stack([right, hr]), down, s, None)

    def _abutment(self, rb: mesh.Ribbon, sp: _Span, row: int):
        """The abutment's face at `row`: from the row's vertices, the kerb's outer edge on each side and the road
        between, down to its foot (`footprint_points`), facing into the span."""
        c0, c1 = rb.road_cols.start, rb.road_cols.stop
        cols = np.arange(c0 - 1, c1 + 1)
        top = np.column_stack([rb.e[row, cols], rb.n[row, cols], rb.h[row, cols]])
        foot, fh = sp.feet[row]
        bottom = np.vstack([top[:1], np.column_stack([foot, fh]), top[-1:]])
        h = float(self.c["heading"][row])
        t = np.array([math.cos(h), math.sin(h), 0.0]) * (1.0 if row == sp.a else -1.0)
        m = len(top)
        pos = np.vstack([top, bottom])
        # Quads between the top and the bottom, row j to j + 1; the first and last are triangles, since the bottom's
        # first and last points are the top's.
        tri = [(0, 1, m + 1)]
        for j in range(1, m - 2):
            tri += [(j, j + 1, m + j + 1), (j, m + j + 1, m + j)]
        tri.append((m - 2, m - 1, 2 * m - 2))
        nrm = np.tile(t, (len(pos), 1))
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(top[:, :2], axis=0).T))])
        uv = np.column_stack([np.concatenate([along, along]) / CONCRETE_TILE_M, pos[:, 2] / CONCRETE_TILE_M])
        return _oriented(pos, nrm, uv, np.array(tri, np.int64))

    def _pier(self, rb: mesh.Ribbon, sp: _Span, at: float, ground) -> list:
        s = np.asarray(self.c["s"], float)
        i = int(np.clip(np.searchsorted(s, at), sp.a + 1, sp.b - 1))
        left, right = self._outer(rb, "L")[i], self._outer(rb, "R")[i]
        width = float(np.hypot(*(left - right)))
        under = float(min(sp.top[i - sp.a]) - DECK_DEPTH_M)
        h = float(self.c["heading"][i])
        across = (left - right) / max(width, 1e-9)
        mid = (left + right) / 2
        along = np.array([math.cos(h), math.sin(h)])
        pieces = [decks.box(mid, along, PIER_HEADSTOCK[1], width - 2 * 0.3, under - PIER_HEADSTOCK[0], under)]
        count = 3 if width >= PIER_COLUMNS_WIDE_M else 2
        reach = max(width / 2 - PIER_EDGE_M, 0.5)
        foot_top = under - PIER_HEADSTOCK[0]
        for off in np.linspace(-reach, reach, count):
            centre = mid + across * off
            g = np.asarray(ground(*_ring(centre, 1.0, 8).T), float)
            low = float(np.nanmin(g)) if np.isfinite(g).any() else foot_top - 2.0
            radius = float(np.clip(0.4 + 0.012 * (foot_top - low), 0.45, 1.0))
            g = np.asarray(ground(*_ring(centre, radius + 0.3, 8).T), float)
            low = min(low, float(np.nanmin(g)) if np.isfinite(g).any() else low)
            if foot_top - low > 0.3:
                pieces.append(decks.prism(centre, radius, low - PIER_BURY_M, foot_top))
        return pieces

    def records(self, rb: mesh.Ribbon) -> list[dict]:
        """The plan with each bridge's geometry for the later stages' checks: its parapets' faces (the kerb's outer
        edge, region coordinates, per side) and, for an open deck, its plan and underside."""
        spans = {sp.bridge["id"]: sp for sp in self.spans}
        out = []
        for b in self.bridges:
            rec = dict(b)
            i0, i1 = b["rows"]
            faces = {}
            for side in "LR":
                k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
                rows = np.flatnonzero(self.parapet[side][i0:i1 + 1]) + i0
                faces[side] = [[round(float(rb.e[r, k]), 3), round(float(rb.n[r, k]), 3), round(float(rb.h[r, k]), 3)]
                               for r in rows]
            rec["parapets"] = faces
            sp = spans.get(b["id"])
            if sp is not None:
                rows = np.arange(sp.a, sp.b + 1)
                left, right = self._outer(rb, "L")[rows], self._outer(rb, "R")[rows]
                rec["deck"] = {
                    "left": [[round(float(x), 3), round(float(y), 3)] for x, y in left],
                    "right": [[round(float(x), 3), round(float(y), 3)] for x, y in right],
                    "underside": [round(float(v), 3) for v in sp.top.min(axis=1) - DECK_DEPTH_M]}
            elif b["look"] == "open":
                rec["look"] = "parapets"
            out.append(rec)
        return out


# -- mesh pieces -------------------------------------------------------------------------------------------------------
# The generic style's pieces are `core.decks`'s (the barrier, rail, posts, headstocks and columns the bridges over the
# route have); these are the shapes only the route's own deck has (its fascia, underside and abutments' faces), as
# `decks.Piece`s, each triangle wound so it faces the way its vertices' normals point.

def _oriented(pos, nrm, uv, tri) -> decks.Piece:
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    flip = (np.cross(p1 - p0, p2 - p0) * nrm[tri].mean(axis=1)).sum(axis=1) < 0
    tri = tri.copy()
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return decks.Piece(pos, nrm, uv, np.asarray(tri, np.int64))


def _face(a: np.ndarray, b: np.ndarray, normal: np.ndarray, s: np.ndarray, heights) -> decks.Piece:
    """A strip along the bridge between two lines of points (n, 3), each pair a row, facing `normal` (n, 3). Its
    texture runs along the bridge by `s`, and across it by `heights` (each line's heights) or by its width."""
    n = len(a)
    pos = np.empty((2 * n, 3))
    pos[0::2], pos[1::2] = a, b
    nrm = np.repeat(np.asarray(normal, float), 2, axis=0)
    if heights is None:
        across = np.hypot(*(b[:, :2] - a[:, :2]).T)
        v = np.column_stack([np.zeros(n), across])
    else:
        v = np.column_stack([np.asarray(heights[0], float), np.asarray(heights[1], float)])
    uv = np.column_stack([np.repeat(s, 2), v.ravel()]) / CONCRETE_TILE_M
    i = np.arange(n - 1) * 2
    tri = np.concatenate([np.column_stack([i, i + 2, i + 1]), np.column_stack([i + 1, i + 2, i + 3])])
    return _oriented(pos, nrm, uv, tri)


def _ring(centre: np.ndarray, radius: float, sides: int) -> np.ndarray:
    a = np.linspace(0.0, 2 * math.pi, sides, endpoint=False)
    return np.asarray(centre, float) + radius * np.column_stack([np.cos(a), np.sin(a)])


def _kerb_mesh(name: str, rb: mesh.Ribbon, side: str, r0: int, r1: int, frame: LocalFrame,
               planks: np.ndarray | None = None) -> Mesh:
    """The kerb strip on `side`, rows r0..r1: the ribbon's road edge and verge columns, so it shares their vertices.
    `planks`: the stations, where it's a timber deck's planks (`core.timber_bridges`), which lie across the road."""
    cols = [rb.road_cols.start - 1, rb.road_cols.start] if side == "L" else [rb.road_cols.stop - 1, rb.road_cols.stop]
    sl = slice(r0, r1 + 1)
    pos = frame.to_ac(rb.e[sl][:, cols], rb.n[sl][:, cols], rb.h[sl][:, cols]).reshape(-1, 3)
    tri = mesh._grid_triangles(r1 - r0 + 1, 2)
    if planks is not None:
        uv = np.column_stack([np.repeat(planks[sl], 2), np.tile([0.0, KERB_M], r1 - r0 + 1)]) / decks.UV_M
        return mesh._mesh(name, timber_bridges.DECK, pos, tri, uv)
    return mesh._mesh(name, KERB_MATERIAL, pos, tri, pos[:, [0, 2]] / CONCRETE_TILE_M)


def _collider(name: str, line: np.ndarray, base: np.ndarray, frame: LocalFrame) -> Mesh:
    """An invisible wall on the parapet's face, COLLIDER below and above the kerb, both windings."""
    n = len(line)
    bottom = frame.to_ac(line[:, 0], line[:, 1], base + COLLIDER[0])
    top = frame.to_ac(line[:, 0], line[:, 1], base + COLLIDER[1])
    pos = np.empty((2 * n, 3))
    pos[0::2], pos[1::2] = bottom, top
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    uv = np.column_stack([np.repeat(dist / 4.0, 2), np.tile([1.0, 0.0], n)])
    i = np.arange(n - 1) * 2
    front = np.concatenate([np.column_stack([i, i + 2, i + 1]), np.column_stack([i + 1, i + 2, i + 3])])
    tri = np.concatenate([front, front[:, [0, 2, 1]]])
    d = np.diff(line, axis=0)
    t = np.vstack([d, d[-1:]])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    side = np.repeat(np.column_stack([-t[:, 1], np.zeros(n), -t[:, 0]]), 2, axis=0)  # horizontal, in AC axes
    return Mesh(name, RAIL_MATERIAL, pos.astype(np.float32), side.astype(np.float32), uv.astype(np.float32),
                tri.astype(np.int64), renderable=False)


# -- reflectors --------------------------------------------------------------------------------------------------------

def reflectors(decks: Decks, rb: mesh.Ribbon, frame: LocalFrame, atlas) -> list[Mesh]:
    """A reflector on a short post on each parapet's top every REFLECTOR_SPACING_M, facing both ways: red seen by the
    traffic it's on the left of, white by the traffic it's on the right of, as guide posts' (`core.furniture`). On the
    furniture's atlas, with its materials, so CSP brightens them at night as it does the posts'. None on a masonry
    bridge's (`core.stone_arches`)."""
    from mapcreator.core import furniture

    if not decks:
        return []
    builder = furniture._Builder(atlas)
    s = np.asarray(decks.c["s"], float)
    heading = np.asarray(decks.c["heading"], float)
    w, d, hgt = REFLECTOR_POST
    rw, rh = REFLECTOR_SIZE
    stone, timber = np.zeros(decks.n, bool), np.zeros(decks.n, bool)
    for b in decks.bridges:
        for style, rows in (("masonry", stone), ("timber", timber)):
            if b.get(style):
                rows[b["rows"][0]:b["rows"][1] + 1] = True
    for side in "LR":
        k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
        outer = decks._outer(rb, side)
        for r0, r1 in _runs(decks.parapet[side] & ~stone):
            if s[r1] - s[r0] < 2.0:
                continue
            for at in np.arange(s[r0] + 1.0, s[r1] - 0.5, REFLECTOR_SPACING_M):
                i = int(np.clip(np.searchsorted(s, at), r0, r1))
                # On the barrier's top, or a timber bridge's top rail.
                share, high = ((timber_bridges.RAIL_U / PARAPET_W, timber_bridges.RAILS[-1][1]) if timber[i]
                               else (0.5, PARAPET_H))
                e, n = np.array([rb.e[i, k], rb.n[i, k]]) * (1 - share) + outer[i] * share
                top = float(rb.h[i, k]) + high
                along = np.array([math.cos(heading[i]), math.sin(heading[i])])
                builder._box(e, n, top, top + hgt, along, w, d, ("white", "white", "white"))
                front, back = (("reflector_red", "reflector_white") if side == "L"
                               else ("reflector_white", "reflector_red"))
                a3 = np.array([along[0], along[1], 0.0])
                x = np.array([-along[1], along[0], 0.0]) * rw / 2
                lo, hi = np.array([0, 0, top + hgt - 0.03 - rh]), np.array([0, 0, top + hgt - 0.03])
                for facing, cell in ((-1.0, front), (1.0, back)):
                    cc = np.array([e, n, 0.0]) + a3 * facing * (d / 2 + furniture.REFLECTOR_GAP_M)
                    sx = x * -facing
                    builder._quad([cc + sx + lo, cc - sx + lo, cc - sx + hi, cc + sx + hi], a3 * facing, cell,
                                  furniture.REFLECTOR_MATERIAL)
    out = builder.meshes(frame)
    for i, m in enumerate(out):
        m.name = f"FURNITURE_BRIDGE_{i}"
    return out


# -- checks ------------------------------------------------------------------------------------------------------------

def checks(records: list[dict], frame: LocalFrame) -> list:
    """Each bridge as the validator's checks see it (`validate.BridgeCheck`), in AC axes."""
    from mapcreator.core import validate

    out = []
    for r in records:
        name = r.get("name") or "an unnamed bridge"
        label = f"{name} at {r['from_m'] / 1000:.2f} km ({r['length_m']:.0f} m)"
        faces = []
        for side in "LR":
            p = np.asarray(r["parapets"][side], float).reshape(-1, 3)
            if len(p) >= 2:
                faces.append((side, frame.to_ac(p[:, 0], p[:, 1], p[:, 2])[:, [0, 2]]))
        deck, under = None, None
        if r.get("deck"):
            left, right = np.asarray(r["deck"]["left"], float), np.asarray(r["deck"]["right"], float)
            under_h = np.asarray(r["deck"]["underside"], float)
            # Less its first and last metre, where the abutment's face and its foot are, and the parapets' own
            # footprint, whose solid hides what's under it.
            if len(left) > 4:
                ring = np.vstack([left[1:-1], right[1:-1][::-1]])
                deck = shapely.Polygon(frame.to_ac(ring[:, 0], ring[:, 1], np.zeros(len(ring)))[:, [0, 2]]
                                       ).buffer(0).buffer(-PARAPET_W - 0.05)
                deck = None if deck.is_empty else deck
                mid = (left + right) / 2
                under = (frame.to_ac(mid[:, 0], mid[:, 1], np.zeros(len(mid)))[:, [0, 2]], under_h - frame.h0)
        out.append(validate.BridgeCheck(label, tuple(faces), deck, under))
    return out


def faults(records: list[dict], ground: list[Mesh], frame: LocalFrame) -> dict[int, list[str]]:
    """What's wrong with each open bridge as built, by its id, for those with anything (`validate.bridge_failures` on
    the meshes just built): the mesh stage builds those on the ground."""
    from mapcreator.core import validate

    chk = checks(records, frame)
    found = validate.bridge_failures(validate.mesh_nodes(ground), [(r["id"], c) for r, c in zip(records, chk)])
    return {k: v for k, v in found.items() if v}


def ground_near(records: list[dict], ground: list[Mesh], frame: LocalFrame) -> dict[int, np.ndarray]:
    """Where the ground as built stands too near each open deck, by the bridge's id: rows of its open span, counted
    from its first (`validate.ground_near_decks`). For `Decks.shorten`."""
    from mapcreator.core import validate

    return validate.ground_near_decks(validate.mesh_nodes(ground),
                                      [(r["id"], c) for r, c in zip(records, checks(records, frame))])


def holes_beside(decks: Decks, ground: list[Mesh], frame: LocalFrame) -> dict[int, list[str]]:
    """The open decks tried again (`Decks.tighten`) that now have a hole in the ground within HOLE_NEAR_M of them, by
    id: ground held another way must not leave one."""
    from mapcreator.core import validate

    spans = [sp for sp in decks.spans if sp.bridge["id"] in decks.tight]
    if not spans:
        return {}
    holes, _ = validate.ground_holes(validate.mesh_nodes(ground))
    if not len(holes):
        return {}
    e, n, _h = frame.from_ac(np.column_stack([holes[:, 0], np.zeros(len(holes)), holes[:, 1]]))
    pts = shapely.points(e, n)
    return {sp.bridge["id"]: ["hole"] for sp in spans if shapely.dwithin(sp.zone, pts, HOLE_NEAR_M).any()}
