"""The ground under a railway: level across it, and across the tracks side by side.

Tracks beside each other stand on one level bank or cutting floor. The DEM shows that where it's fine and the line is
mapped to the metre. Where the line is a few metres out, or the DEM's cells are too wide, the ground under it slopes across,
and each track stood at its own height: four in Elimbah, Queensland (Dec 2026), were four steps with a wall between each and
the next. There 6 in 10 of the tracks side by side were over 0.3 m apart, and in Ashfield, New South Wales, 8 in 10.

So the ground is made level out to HALF_M from a track's middle, at the mean of what the DEM has under the tracks side by
side, smoothed along them. From there it may climb or fall from that level by SLOPE at most until it's the DEM's again. A
railway's bridges are left as they are, and so is the ground within CLEAR_M of the route's own road: no road's height is
changed. Trams run on the street and need none of it.
"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import railways

HALF_M = 3.0  # the bed's foot (`railways.BED_BASE_M`) and a path beside it
SLOPE = 1 / 1.5  # a bank's, of earth (estimate)
REACH_M, FADE_M = 15.0, 5.0  # how far from a track the ground is changed at all, and the fade to it
BESIDE_M = 7.0  # tracks no further apart than this, middle to middle, share a level; most stand 3.7 to 5 m apart
APART_M = 2.5  # but two with this much between them in height are a line and another on its own bank
ALONG_DEG = 15.0  # and they run the same way
SMOOTH_M = 10.0
COMPARE_M = 30.0  # how high two tracks stand is compared over this much of them, not at one place
ROUNDS = 4
SHARES = 50  # each round's, from track to track: eight side by side end up within a few centimetres
CLEAR_M, EASE_M = 2.0, 6.0  # past the route's edge the ground is the DEM's, and wholly the railway's this much further
POINTS_M, POINTS_CLEAR_M = 6.0, 2.0  # the terrain's points along a bed's foot, and how far they keep off others
ONE_THREAD = 300  # points: fewer are found sooner by one thread than several take to start


def level(dem, doc: dict | None, xy: np.ndarray, half: np.ndarray, reach_m: float):
    """`dem` with its ground level under the railways of `doc` (railways.json), or `dem` itself where there's nothing to do.
    `xy`, `half`: the route's stations, and its half width at each, verge and all. The DEM's corridor must be loaded."""
    if not doc or not doc.get("lines"):
        return dem
    found = [t for t in railways.tracks({**doc, "meets": []}, xy, reach_m=reach_m) if not t.is_kind(railways.TRAM).all()]
    if not found:
        return dem
    at, along, s, which, ok = _stations(found)
    ground = np.asarray(dem.sample(at[:, 0], at[:, 1]), float)
    ok &= np.isfinite(ground)
    if ok.sum() < 3:
        return dem
    at, along, s, which, ground = at[ok], along[ok], s[ok], which[ok], ground[ok]
    tops = _levels(at, along, s, which, ground)
    return LevelGround(dem, at, along, tops, _grades(s, which, tops), np.asarray(xy, float), np.asarray(half, float))


def _stations(found) -> tuple[np.ndarray, ...]:
    at = np.concatenate([t.xy for t in found])
    left = np.concatenate([railways._left(t.xy) for t in found])
    # A track's stations either side of a bridge or a tram's stretch are two runs: nothing is smoothed across it.
    keep = [~t.bridge & ~t.is_kind(railways.TRAM) for t in found]
    which, n = [], 0
    for k in keep:
        run = np.cumsum(np.r_[0, np.diff(k.astype(int)) != 0])
        which.append(n + run)
        n += run[-1] + 1
    return at, np.column_stack([left[:, 1], -left[:, 0]]), np.concatenate([t.s for t in found]), np.concatenate(which), \
        np.concatenate(keep)


def _runs(which: np.ndarray) -> list[slice]:
    edge = np.flatnonzero(np.r_[True, np.diff(which) != 0, True])
    return [slice(a, b) for a, b in zip(edge[:-1], edge[1:])]


def _levels(at, along, s, which, ground) -> np.ndarray:
    """The level of the ground at each station: shared by the tracks beside each other, smoothed along each."""
    i, j = cKDTree(at).query_pairs(BESIDE_M + railways.STEP_M, output_type="ndarray").T.reshape(2, -1)
    apart = at[j] - at[i]
    ahead = (apart * along[i]).sum(axis=1)
    across = np.abs(apart[:, 0] * along[i][:, 1] - apart[:, 1] * along[i][:, 0])
    usual = ground.copy()
    for run in _runs(which):
        usual[run] = railways._smoothed(s[run], ground[run], COMPARE_M)
    same_way = np.abs((along[i] * along[j]).sum(axis=1)) >= np.cos(np.radians(ALONG_DEG))
    pair = ((which[i] != which[j]) & same_way & (across <= BESIDE_M) & (np.abs(ahead) <= railways.STEP_M / 2 + 0.01)
            & (np.abs(usual[i] - usual[j]) <= APART_M))
    i, j, n = i[pair], j[pair], len(at)
    share = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr() + diags(np.ones(n)).tocsr()
    share = diags(1.0 / np.asarray(share.sum(axis=1)).ravel()) @ share
    out = ground.copy()
    for _ in range(ROUNDS):
        for _ in range(SHARES):
            out = share @ out
        for run in _runs(which):
            out[run] = railways._smoothed(s[run], out[run], SMOOTH_M)
    return out


def _grades(s, which, tops) -> np.ndarray:
    out = np.zeros(len(s))
    for run in _runs(which):
        if run.stop - run.start > 1:
            out[run] = np.gradient(tops[run], s[run])
    return out


class LevelGround:
    """A DEM whose `sample` is level under the railways (module notes). Everything else is the DEM's."""

    def __init__(self, dem, at, along, tops, grades, route_xy, route_half):
        self._dem, self._at, self._along, self._tops, self._grades = dem, at, along, tops, grades
        self._tree, self._route, self._half = cKDTree(at), cKDTree(route_xy), route_half

    def __getattr__(self, name):
        return getattr(self._dem, name)

    def rail_edges(self, corridor, footprint, beside: np.ndarray) -> np.ndarray:
        """Points for the terrain along the foot of the outer tracks' beds, so that its triangles, 16 m wide far from the
        road, follow the level ground: inside `corridor`, off the roads' own `footprint` and off the points of `beside`."""
        left = np.column_stack([-self._along[:, 1], self._along[:, 0]])
        near = self._route.query(self._at)[0] <= railways.RAILS_M
        pts = np.concatenate([(self._at + side * HALF_M * left)[near] for side in (1, -1)])
        pts = pts[self._tree.query(pts, workers=cpus.count())[0] >= HALF_M - 0.5]  # not between two tracks
        if len(pts):
            _, first = np.unique(np.floor(pts / POINTS_M), axis=0, return_index=True)
            pts = pts[np.sort(first)]
        if len(pts) and len(beside):
            pts = pts[cKDTree(beside).query(pts)[0] >= POINTS_CLEAR_M]
        clear = footprint.buffer(POINTS_CLEAR_M)
        for g in (corridor, clear):
            shapely.prepare(g)
        return pts[shapely.contains_xy(corridor, *pts.T) & ~shapely.contains_xy(clear, *pts.T)]

    def sample(self, x, y):
        ground = self._dem.sample(x, y)
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        p = np.column_stack([x.ravel(), y.ravel()])
        threads = cpus.count() if len(p) > ONE_THREAD else 1
        d, k = self._tree.query(p, distance_upper_bound=REACH_M + railways.STEP_M, workers=threads)
        near = np.flatnonzero(np.isfinite(d))
        if not len(near):
            return ground
        p, k = p[near], k[near]
        z = np.asarray(ground, float).ravel()[near]
        apart = p - self._at[k]
        ahead = (apart * self._along[k]).sum(axis=1)
        across = np.abs(apart[:, 0] * self._along[k][:, 1] - apart[:, 1] * self._along[k][:, 0])
        off = np.hypot(across, np.maximum(np.abs(ahead) - railways.STEP_M / 2, 0.0))
        top = self._tops[k] + self._grades[k] * np.clip(ahead, -railways.STEP_M, railways.STEP_M)
        room = np.maximum(off - HALF_M, 0.0) * SLOPE
        shift = np.clip(z, top - room, top + room) - z
        far, which = self._route.query(p, workers=threads)
        w = np.clip((far - self._half[which] - CLEAR_M) / EASE_M, 0.0, 1.0) * np.clip((REACH_M - off) / FADE_M, 0.0, 1.0)
        out = np.array(ground, float)
        out.reshape(-1)[near] = np.where(np.isfinite(shift), z + shift * w * w * (3 - 2 * w), z)
        return out
