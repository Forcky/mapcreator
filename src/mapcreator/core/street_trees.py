"""A council's street trees in the nature strips and footpaths of kerbed town roads (the kerbs and footpaths research's
phase 2, Q12: "Hobart's own street trees ... standing 0.8-1.3 m behind the kerb as they really do"; Patrick: yes).

The data (`providers.councils.street_trees`, the City of Hobart's road trees) is a point per tree and nothing more:
no species, height or canopy width. So:

**Where they apply** (`covered`): on a kerbed side (`core.kerbs`) whose kerb is the same council's own line, found
within COVER_REACH_M along the road. The council's tree layer covers its own roads, and its kerb lines tell where its
roads are; a kerb from another council's lines or from the rule (Glenorchy, Clarence, a Hobart road the council has
no kerb line for) gets nothing here, and its trees stay as they were. A council that publishes trees but no kerb lines
(the Cities of Melbourne and Sydney: their kerbs are the rule's) covers a kerbed side where one of its trees
stands within AREA_REACH_M of the station (`covered_near`): its tree layer is the proof that the road is its own, and
a street of a neighbouring council more than that from any of its trees keeps its trees as they were.

**What they replace** (`zone`): on those sides, the canopy-model crowns and WorldCover trees from the road out to the
kerb face plus REPLACE_M or the footpath's back edge, whichever is further (the research: "Hobart's street trees replace
generic trees within 3 m of a kerb"; the footpath reaches the reserve's edge, 2.2-2.8 m behind the kerb by the
measured medians), and any within MATCH_M of a council tree wherever it stands (a crown is found up to a few metres off
its trunk). A council tree is a real tree at its trunk; a crown there is the same tree seen from above.

**Where each stands** (`place`): at its own point, moved square to the road only as far as the trees' clear zones
need (`core.kerbs.clear_zones`, #45): at least TREE_BEHIND_M behind the kerb face, and no further than TREE_INTO_PATH_M
into the footpath unless past its back edge (by PAST_BACK_M). A taller tree stands further back in that band
(`min_behind`), so its trunk's collider (`core.scenery.trunk_colliders`) never reaches the kerb's hidden ramp: a
trunk is drawn up to TRUNK_PER_M wide for each metre of height, but for a date palm's or a fig's, which counts as a
taller tree's here (`treefx.street_trunks`). A council tree further than MAX_MOVE_M from such a
place is left out, as is one outside the reserve (`ON_ROAD_M` inside the face to the zone's outer edge).
Where neither the kerb nor the footpath's back edge was measured (`assumed`: the rule's kerb and a standard-width path,
as in Sydney, with no kerb lines or land parcels to read), a tree 2 m behind our kerb face says that the kerb is
misplaced, not that the tree stands on grass behind the footpath. There every tree in the reserve goes into the band at
the kerb, however far that is within it, and none past the back edge (on two Sydney roads 104 of 223 stood on grass
otherwise, 23 Dec 2026).

A council whose trees stand further back than a footpath's width, on wide grass verges (the ACT's: half of its roadside
trees are 3 to 10 m behind the kerb), has a verge of its own (`verge_m`): its trees up to that far behind the face are
this road's, and replace the generic ones there, and only the paved footpath is kept clear of them, not the grass
behind it (`on_verges`). There the real footpath is usually well back from the kerb and the tree in grass between them,
but ours is drawn at the kerb: so a tree that would stand on it moves out onto the grass behind, its whole trunk clear
of the paving. Where the paving is wider than VERGE_PATH_M (a shopping street) it stands at the kerb, as elsewhere.

On a nature strip (`core.kerbs`: grass from the kerb to a footpath drawn behind it) a tree stands where it does, clear
of the kerb and STRIP_EDGE_M short of the footpath, or past the footpath, whichever is nearer.

**Its kind and size** (the scenery stage): a species from the layer where it names one (`core.species.
street_look`), else `species.STREET`; its height from the layer, else from the canopy-model crown it replaces
(within MATCH_M), else drawn from its family's range; never above MAX_HEIGHT_M, the tallest whose trunk still clears
the ramp from TREE_INTO_PATH_M back.

**Signs** (`crowding`, the track stage, once the signs and the trees both stand): a sign's, signal's or name blade's
place is a rule's, and theirs at the kerb is the trees' own band, so some land in a tree. A council tree within
SIGN_CLEAR_M of one is left out, as is one hiding a speed sign or curve marker from the traffic it faces: within
SIGN_SIGHT_M in front of the face and SIGN_SIDE_M to either side. The kerb is kept clear there in reality too, and a
sign that can't be read is worse than a tree missing from a row (in game on Glebe Point Road, 23 Dec 2026: a 40 sign
hidden by leaves, two name blades through trunks).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import kerbs as kc

REPLACE_M = 3.0  # generic trees replaced from the road to this far behind the kerb face, or the footpath's back edge
MATCH_M = 3.0  # a generic tree within this of a council tree is that tree
COVER_REACH_M = 15.0  # a side is covered where the council's own kerb line is found within this along the road
COVER_SAMPLE_M = 2.0
AREA_REACH_M = 60.0  # no kerb lines of its own: a kerbed side is the council's within this of its trees (estimate)
ALONG_M = 2.0  # a council tree further than this along the road from its nearest station is past the route's end
ON_ROAD_M = 1.0  # a council tree up to this inside our kerb face is the reserve's (a build-out the kerb smooths over)
MAX_MOVE_M = 1.5  # moved further than this to where a tree may stand, it's left out (estimate)
PAST_BACK_M = 0.3
PAVING_BACK_M = 0.7  # a generic tree's trunk, up to about 0.6 m in radius, stands this far behind such a path
VERGE_PATH_M = 2.5  # with verges (`verge_m`), a footpath no wider than this has grass behind it, where its trees go
VERGE_MOVE_M = 3.0  # and they may move this far to get there: from ON_ROAD_M inside the face to behind a 1.5 m path
STRIP_EDGE_M = 0.4
EDGE_M = 0.03  # a tree moved into the band stands this far inside it, clear of the clear zones' edges between stations
KERB_BACK_M = kc.KC_WIDTH_M - kc.CHANNEL_M  # the kerb's back, where its hidden ramp ends, behind the face
TRUNK_PER_M = 0.026  # a trunk's drawn radius per metre of height: the street models' up to 0.022, times width 1.15
TRUNK_SLACK_M = 0.1
MAX_HEIGHT_M = 27.0  # (TREE_INTO_PATH_M - EDGE_M - KERB_BACK_M - TRUNK_SLACK_M) / TRUNK_PER_M is 27.7
MIN_HEIGHT_M = 3.0
SIGN_CLEAR_M = 1.2  # between a trunk's middle and the nearest part of a sign, signal, name blade or their posts
SIGN_SIGHT_M = 12.0  # in front of a speed sign's face (estimate: further back, the driver sees it from the lane)
SIGN_SIDE_M = 1.5


def min_behind(height) -> np.ndarray:
    """How far behind the kerb face a tree this tall stands at least: its trunk's collider clear of the kerb's ramp by
    TRUNK_SLACK_M, within the band the clear zones allow."""
    h = np.asarray(height, float)
    return np.clip(KERB_BACK_M + TRUNK_SLACK_M + TRUNK_PER_M * h, kc.TREE_BEHIND_M, kc.TREE_INTO_PATH_M)


def clear_of_ramps(points, height, xy, heading, half_l, half_r, kerbs: kc.Kerbs) -> np.ndarray:
    """Whether each tree's trunk collider clears the kerb's hidden ramp (a road mesh) by TRUNK_SLACK_M: always, off a
    kerbed side; on one, where it stands KERB_BACK_M + TRUNK_SLACK_M + TRUNK_PER_M x its height or more behind the kerb
    face, as a council tree does (`min_behind`). The clear zones (`kerbs.clear_zones`) let any tree stand from
    TREE_BEHIND_M behind the face, and a big trunk there reached the ramp. TRUNK_PER_M bounds the trunk of every
    Tree FX model that draws a generic tree (`treefx.KINDS`), not just the street ones'; a tree too short to be drawn at its own height (`treefx.SIZE_CLIP`) is drawn with a
    trunk under 0.35 m, which clears the ramp from TREE_BEHIND_M."""
    points, height = np.asarray(points, float).reshape(-1, 2), np.asarray(height, float)
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    if not len(points) or len(xy) < 2:
        return np.ones(len(points), bool)
    _, i = cKDTree(xy).query(points)
    nrm = np.column_stack([-np.sin(heading[i]), np.cos(heading[i])])
    across = ((points - xy[i]) * nrm).sum(axis=1)
    left = across > 0
    face = np.where(left, np.asarray(half_l, float)[i], np.asarray(half_r, float)[i]) + kc.CHANNEL_M
    kerbed = np.where(left, kerbs.k["L"][i], kerbs.k["R"][i]) > 0.5
    return ~kerbed | (np.abs(across) - face >= KERB_BACK_M + TRUNK_SLACK_M + TRUNK_PER_M * height)


def covered(s, xy, heading, kerbs: kc.Kerbs, council_kerbs: list) -> dict:
    """Per side ("L", "R"), the stations whose kerb is the council's own (`council_kerbs`: its Top of Kerb lines),
    found within COVER_REACH_M along the road; all False without its lines."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    n = len(s)
    out = {side: np.zeros(n, bool) for side in "LR"}
    on = (kerbs.k["L"] > 0.5) | (kerbs.k["R"] > 0.5)
    if not council_kerbs or not on.any() or n < 2:
        return out
    step = float(s[1] - s[0])
    every = max(int(round(COVER_SAMPLE_M / step)), 1)
    idx = np.flatnonzero(on)[::every]
    found = kc.council_sides(xy, heading, idx, council_kerbs, [])
    reach = max(int(round(COVER_REACH_M / step)), 1)
    for side in "LR":
        hit = np.zeros(n, bool)
        hit[idx[np.isfinite(found[side][0])]] = True
        out[side] = maximum_filter1d(hit.astype(np.uint8), 2 * reach + 1, mode="constant").astype(bool) & (
            kerbs.k[side] > 0.5)
    return out


def covered_near(xy, kerbs: kc.Kerbs, trees_xy, reach_m: float = AREA_REACH_M) -> dict:
    """Per side ("L", "R"), the kerbed stations within `reach_m` of one of a council's trees (`trees_xy`): where a
    council without kerb lines of its own has its trees (module notes); all False without any."""
    xy, trees_xy = np.asarray(xy, float), np.asarray(trees_xy, float).reshape(-1, 2)
    n = len(xy)
    if not len(trees_xy) or n < 2:
        return {side: np.zeros(n, bool) for side in "LR"}
    d, _ = cKDTree(trees_xy).query(xy, distance_upper_bound=reach_m)
    near = np.isfinite(d)
    return {side: near & (kerbs.k[side] > 0.5) for side in "LR"}


def on_verges(kerbs: kc.Kerbs) -> kc.Kerbs:
    """The kerbs with each footpath ending at its paving, so that trees may stand on the grass behind it. A nature strip
    keeps its width."""
    return replace(kerbs, path={side: np.where(kerbs.paved[side] > 0, np.minimum(kerbs.path[side], kerbs.paved[side]),
                                               kerbs.path[side]) for side in "LR"})


def _outer(half: np.ndarray, kerbs: kc.Kerbs, side: str,
           verge_m: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The kerb face, the footpath's back edge and the zone's outer edge per station, metres from the centreline."""
    face = np.asarray(half, float) + kc.CHANNEL_M
    back = face + kerbs.path[side]
    return face, back, np.maximum(back, face + max(REPLACE_M, verge_m))


def zone(xy, heading, half_l, half_r, kerbs: kc.Kerbs, sides: dict, verge_m: float = 0.0) -> shapely.Geometry:
    """Where the council's trees replace generic ones: on each covered side, from the centreline to the zone's outer
    edge (module notes)."""
    parts = []
    zero = np.zeros(len(xy))
    for side, half in (("L", half_l), ("R", half_r)):
        if sides[side].any():
            _, _, outer = _outer(half, kerbs, side, verge_m)
            parts.append(kc.band(xy, heading, sides[side], side, zero, outer))
    return shapely.union_all(parts) if parts else shapely.Polygon()


def paving(xy, heading, half_l, half_r, kerbs: kc.Kerbs) -> shapely.Geometry:
    """Where no generic tree stands on a road with verges (`verge_m`), whoever's its kerbs are: from the centreline to
    a trunk's room behind each footpath no wider than VERGE_PATH_M."""
    zero, parts = np.zeros(len(xy)), []
    for side, half in (("L", half_l), ("R", half_r)):
        on = (kerbs.k[side] > 0.5) & (kerbs.path[side] <= VERGE_PATH_M)
        if on.any():
            face, back, _ = _outer(half, kerbs, side)
            back = np.where(kerbs.paved[side] > 0, back + PAVING_BACK_M, face)
            parts.append(kc.band(xy, heading, on, side, zero, back))
    return shapely.union_all(parts) if parts else shapely.Polygon()


@dataclass
class Placed:
    """The council trees placed: which of the points (`index`), where each stands, how far behind the kerb face, and
    how far it moved; and how many were left out, by reason."""
    index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    behind_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    moved_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    side: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="<U1"))
    left_out: dict = field(default_factory=dict)


def place(points, height, xy, heading, half_l, half_r, kerbs: kc.Kerbs, sides: dict,
          assumed: dict | None = None, verge_m: float = 0.0) -> Placed:
    """Each council tree beside a covered kerb, in its reserve, where it may stand (module notes). `assumed`: per side,
    the stations whose kerb and footpath are both the rule's. Points elsewhere (another street, beyond the reserve,
    past the route's ends) aren't counted as left out: they aren't this road's. One further inside the kerb face than
    ON_ROAD_M is, as `on_the_road` (a tree in a build-out or a median, or a road narrower than drawn)."""
    points, height = np.asarray(points, float).reshape(-1, 2), np.asarray(height, float)
    xy, heading = np.asarray(xy, float), np.asarray(heading, float)
    out = Placed(left_out={"too_far_to_move": 0, "on_the_road": 0})
    if not len(points) or len(xy) < 2:
        return out
    _, i = cKDTree(xy).query(points)
    t = np.column_stack([np.cos(heading[i]), np.sin(heading[i])])
    nrm = np.column_stack([-np.sin(heading[i]), np.cos(heading[i])])
    rel = points - xy[i]
    along, across = (rel * t).sum(axis=1), (rel * nrm).sum(axis=1)
    left = across > 0
    off = np.abs(across)
    # The kerb face and the footpath's edge where the tree is, between its two stations, as the clear zones draw them.
    step = float(np.median(np.hypot(*np.diff(xy, axis=0).T)))
    f = np.clip(i + along / max(step, 1e-6), 0, len(xy) - 1)
    j0 = np.minimum(np.floor(f).astype(int), len(xy) - 2)
    w = f - j0

    def at(a):
        return a[j0] * (1 - w) + a[j0 + 1] * w

    geo = {side: [at(a) for a in _outer(h, kerbs, side, verge_m)] for side, h in (("L", half_l), ("R", half_r))}
    on_strip = np.where(left, kerbs.paved["L"][i] <= 0, kerbs.paved["R"][i] <= 0)
    face = np.where(left, geo["L"][0], geo["R"][0])
    back = np.where(left, geo["L"][1], geo["R"][1])
    outer = np.where(left, geo["L"][2], geo["R"][2])
    cover = np.where(left, sides["L"][i], sides["R"][i])
    beside = cover & (np.abs(along) <= ALONG_M) & (off <= outer)
    mine = beside & (off >= face - ON_ROAD_M)
    behind = off - face
    path = back - face
    top = kc.TREE_INTO_PATH_M - EDGE_M
    lo = np.minimum(min_behind(height) + EDGE_M, top)
    in_band = np.clip(behind, lo, top)
    past = np.maximum(behind, path + PAST_BACK_M)
    target = np.where(np.abs(in_band - behind) <= np.abs(past - behind), in_band, past)
    rule = np.zeros(len(points), bool) if assumed is None else np.where(left, assumed["L"][i], assumed["R"][i])
    target = np.where(rule, in_band, target)
    furthest = np.full(len(points), MAX_MOVE_M)
    if verge_m:
        grass = path <= VERGE_PATH_M
        clear = np.where(path > 0, path + np.maximum(PAST_BACK_M, height * TRUNK_PER_M + TRUNK_SLACK_M), 0.0)
        target = np.where(grass, np.maximum(behind, np.maximum(clear, min_behind(height) + EDGE_M)), target)
        furthest[grass] = VERGE_MOVE_M
    if on_strip.any():
        in_strip = np.clip(behind, lo, np.maximum(path - STRIP_EDGE_M, lo))
        beyond = np.maximum(behind, path + kc.USUAL_PATH_M + STRIP_EDGE_M)
        nearer = np.where(np.abs(in_strip - behind) <= np.abs(beyond - behind), in_strip, beyond)
        target = np.where(on_strip, np.where(face + beyond <= outer, nearer, in_strip), target)
    moved = np.abs(target - behind)
    far = mine & ~rule & (moved > furthest)
    keep = mine & ~far
    sign = np.where(left, 1.0, -1.0)
    new = xy[i] + t * along[:, None] + nrm * (sign * (face + target))[:, None]
    k = np.flatnonzero(keep)
    out.index, out.xy, out.behind_m, out.moved_m = k, new[k], target[k], moved[k]
    out.side = np.where(left[k], "L", "R")
    out.left_out["too_far_to_move"] = int(far.sum())
    out.left_out["on_the_road"] = int((beside & ~mine).sum())
    return out


def crowding(trees, standing, faces, normals) -> np.ndarray:
    """Which trees (plan places) crowd a sign (module notes): `standing` the plan places of the signs', signals' and
    posts' parts, `faces` and `normals` each speed sign's face, its middle and the way it faces."""
    trees = np.asarray(trees, float).reshape(-1, 2)
    out = np.zeros(len(trees), bool)
    if len(trees) and len(standing):
        out |= cKDTree(np.asarray(standing, float)).query(trees)[0] < SIGN_CLEAR_M
    for p, n in zip(np.asarray(faces, float).reshape(-1, 2), np.asarray(normals, float).reshape(-1, 2)):
        rel = trees - p
        ahead, side = rel @ n, np.abs(rel @ np.array([-n[1], n[0]]))
        out |= (ahead > 0) & (ahead < SIGN_SIGHT_M) & (side < SIGN_SIDE_M)
    return out


def crown_heights(points, crown_xy, crown_h, reach_m: float = MATCH_M) -> np.ndarray:
    """The height of the nearest crown within `reach_m` of each point, NaN where there's none."""
    points = np.asarray(points, float).reshape(-1, 2)
    out = np.full(len(points), np.nan)
    if not len(points) or not len(crown_xy):
        return out
    d, j = cKDTree(np.asarray(crown_xy, float)).query(points, distance_upper_bound=reach_m)
    ok = np.isfinite(d)
    out[ok] = np.asarray(crown_h, float)[j[ok]]
    return out


def replaced(trees_xy, where: shapely.Geometry, council_xy, reach_m: float = MATCH_M) -> np.ndarray:
    """Which generic trees the council's replace: those in `where` (`zone`) and those within `reach_m` of a council
    tree (`council_xy`, its own points)."""
    trees_xy = np.asarray(trees_xy, float).reshape(-1, 2)
    out = np.zeros(len(trees_xy), bool)
    if not len(trees_xy):
        return out
    if not where.is_empty:
        shapely.prepare(where)
        out |= shapely.contains_xy(where, trees_xy[:, 0], trees_xy[:, 1])
    if len(council_xy):
        d, _ = cKDTree(np.asarray(council_xy, float)).query(trees_xy, distance_upper_bound=reach_m)
        out |= np.isfinite(d)
    return out
