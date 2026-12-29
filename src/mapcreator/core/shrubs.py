"""Heath, scrub and gorse beside the road, as standing bushes: how thick, how tall, and where.

The vegetation maps say where heath, scrub and gorse grow, not where a bush stands, so the bushes are estimates and
ATTRIBUTION.txt says so (`NOTE`). What is known is how much of the ground they cover and about how tall they are:

- **Tasmania:** by TASVEG community, from the State's Vegetation Condition Benchmarks (NRE Tas, "Scrub, Heathland and
  Coastal Complexes"): the dominant shrub layer's cover, and the height its description gives. The communities whose
  benchmark hasn't been read take the middle of those like them (`_LIKE_HEATH`, `_LIKE_SCRUB`).
- **Gorse:** TASVEG's weed polygons say which weed they hold (WEED_TYPE; `GO` is gorse). Only those get gorse, and other
  weeds get nothing. NRE Tas: it "may grow to a height and diameter in excess of 3 metres". Its cover is an estimate,
  from the 70 to 85% measured in New Zealand stands three to ten years after fire (US Forest Service's FEIS review).
- **The mainland:** wherever the ground class is heath (`core.landcover`: Victoria's EVCs, NSW's SVTM, Queensland's REs,
  else NVIS, less paddocks and bare ground), at the middle of Victoria's EVC benchmarks for heathlands and heathy
  woodlands (medium shrubs, 1 to 5 m by the State's definition: 30 to 55% cover). No open map there says where gorse is.
- **New Zealand:** a height model shows where bush growing back stands and how tall, whatever a map has there, on the
  cuttings too (`from_ground`). So it stands there, that tall, and out over the hills (`HILLS`).

A drawn bush is a clump of several shrubs, CLUMP_M in radius, and the cover becomes a chance per clump. A heath in full
cover would take thousands of clumps a kilometre, so they thin with distance from the road (`Band`) out to REACH_M,
and at most MAX_PER_KM stand in any kilometre; past that the ground's own texture and grass pieces carry the look.
Crowns of 4 m and over are trees, and the trees' own stage draws them: these stop at MAX_HEIGHT_M.

Nothing here is solid: a bush gives way to a car, and its stems are far thinner than the trees' colliders start at.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import grass, treefx
from mapcreator.core.ferns import kilometre_budgets

NOTE = ("Heath, scrub and gorse bushes are modelled: the vegetation data above says where they grow, not where each one",
        "stands, so their positions and sizes are estimates.")
REACH_M = 35.0  # from the centreline
FULL_M = 12.0  # at their full share this far out, thinning to FAR_SHARE at REACH_M
FAR_SHARE = 0.15
MAX_PER_KM = 1000.0
SPACING_M = 2.2  # candidates' spacing
TRUNK_CLEAR_M = 1.2  # from a tree's trunk
HEATH, GORSE, BUSH = 0, 1, 2  # which model draws it
CLUMP_M = (1.2, 1.35, 1.8)  # a clump's radius, by model
MAX_HEIGHT_M, MIN_HEIGHT_M = 3.2, 0.5
HEIGHT_SPREAD = 0.22  # of the mean
FOOT = 0.8  # of a clump's radius: where its foot meets the ground
FOOT_GAP_M = 0.1  # daylight under its downhill side that the grass hides

# TASVEG code: (cover, height in metres). The benchmarks' covers; heights are the middle of the range they describe,
# below the 4 m where a crown is a tree.
_BENCHMARKS = {
    "SCH": (0.90, 1.0),  # "about 1m"
    "SCL": (0.80, 0.8),  # "never reaching greater than 1 m"
    "SHW": (0.70, 1.8),  # "to 2 (-3) m tall"
    "SMM": (0.75, 1.5),  # "1-2 m high"
    "SLS": (0.60, 1.8),  # its heathland "between 1 to 2 m", its scrub "between 2 to 5 m": one code for both
    "SLG": (0.50, 2.0),  # heathland 45%; scrub 60%, "2 to 5 m"
    "SMR": (0.75, 2.5),  # "2-3 (5) m high"
    "SSC": (0.80, 2.8),  # "generally between 2-8m tall"
    "SLL": (0.70, 2.8),  # "from 2 to 8 m high"
    "SMP": (0.70, 2.6),  # no height given: as scrub
    "SSW": (0.60, 2.0),  # no height given
    "SBR": (0.90, 2.9),  # "4-8 m high": mostly trees here
}
_LIKE_HEATH, _LIKE_SCRUB = (0.70, 1.2), (0.70, 2.6)
TASVEG = {**{c: _LIKE_HEATH for c in "SHS SSZ".split()},
          **{c: _LIKE_SCRUB for c in "SAL SBM SCA SED SKA SRE SSK SWR SWW".split()}, **_BENCHMARKS}
GORSE_WEED = "GO"  # TASVEG's WEED_TYPE
GORSE_COVER = (0.70, 1.9)
MAINLAND_HEATH = (0.40, 1.5)
# Where a height model shows the bush and says how tall it is (`from_ground`): as thick as Tasmania's scrub, on any ground
# but these, each clump as wide as it's tall allows.
MEASURED_COVER = 0.70
NOT_BUSH = (grass.CROP, grass.BARE, grass.WET)
TREE_M = 4.0  # from here up it's a tree's crown
BUSH_SPREAD, BUSH_RADIUS_M = 0.9, (0.9, 2.6)
BELOW_M = 2.5  # ground this far under the road is out of a driver's sight (`Band.below`)
STEEP, LEVEL_SHARE = 0.5, 0.5  # on slopes gentler than the first, the share that stands
STEEP_FACE, FACE_SHARE = 0.9, 1.5  # as steep as a cutting, and how many times as thick they stand there


@dataclass(frozen=True)
class Band:
    """How thickly bushes stand at one range of distances from the centreline."""

    reach: tuple[float, float]  # metres
    share: tuple[float, float]  # of their cover, at `full` and nearer, and at the far end of `reach`
    full: float
    spacing: float  # the candidates'
    per_km: float  # the most in any kilometre
    wider: float = 1.0  # how much wider than its own each is drawn
    below: float = 1.0  # the share of measured bush that stands on ground BELOW_M under the road

    def weight(self, d: np.ndarray) -> np.ndarray:
        near, far = self.share
        return np.clip(near - (near - far) * (d - self.full) / (self.reach[1] - self.full), min(near, far), near)


BESIDE = Band((0.0, REACH_M), (1.0, FAR_SHARE), FULL_M, SPACING_M, MAX_PER_KM)
# Bush that's measured stands on the hills too, as far as the small trees among it do (`scenery.NEAR_M`): fewer, wider
# clumps farther out, over ground that's its colour (`grass.BUSH_FROM_M`). A hundred thousand on one road, out to 600 m, took
# a sixth off the frame rate, and far off each was a flat dash on a hill the ground's own picture draws better.
HILLS = (Band((0.0, 45.0), (1.0, 0.5), 25.0, 2.0, 4000.0, below=0.3), Band((45.0, 250.0), (0.5, 0.08), 45.0, 4.5, 1300.0, 1.4))


@dataclass
class Cover:
    share: np.ndarray  # of the ground under bushes, 0 to 1
    height: np.ndarray  # their mean height there, metres
    model: np.ndarray  # HEATH, GORSE or BUSH

    @classmethod
    def none(cls, n: int) -> Cover:
        return cls(np.zeros(n), np.ones(n), np.full(n, HEATH))


def tasveg_cover(code: str, weed: str = "") -> tuple[float, float, int]:
    """(cover, height, model) for a TASVEG community and the weed mapped in it; no cover where no bushes grow."""
    if weed == GORSE_WEED:
        return (*GORSE_COVER, GORSE)
    return (*TASVEG.get(code, (0.0, 1.0)), HEATH)


def from_communities(vmap) -> Callable[[np.ndarray], Cover]:
    """Tasmania's cover at points, from its communities (`species.VegetationMap`)."""
    table = np.array([tasveg_cover(c.code, c.weed) for c in vmap.communities] + [(0.0, 1.0, HEATH)], dtype=float)

    def at(xy: np.ndarray) -> Cover:
        rows = table[vmap.at(xy)]  # -1, no community, is the last row
        return Cover(rows[:, 0], rows[:, 1], rows[:, 2].astype(int))

    return at


def _rise(ground: Callable, xy: np.ndarray) -> np.ndarray:
    """How far the ground climbs for each metre at points, over 4 m; 0 where there's none."""
    x, y = np.asarray(xy, dtype=float).T
    return np.nan_to_num(np.hypot(ground(x + 2, y) - ground(x - 2, y), ground(x, y + 2) - ground(x, y - 2)) / 4)


def from_ground(gmap, ground: Callable | None = None) -> Callable[[np.ndarray], Cover]:
    """The mainland's cover at points, from its ground classes (`grass.GroundMap`): heath only, or
    what the map's own `bushes` says. Where the map knows how high what grows on it stands (`grown`, New Zealand's), bushes
    stand where there are some, that tall; under trees too on a face as steep as a cutting (by `ground`, its height at
    points), where they're seen and not hidden by the wood's edge."""
    grown = getattr(gmap, "grown", None)

    def at(xy: np.ndarray) -> Cover:
        out = Cover.none(len(xy))
        key = gmap.classes(xy)
        for k, (share, height, model) in (getattr(gmap, "bushes", None) or {grass.HEATH: (*MAINLAND_HEATH, HEATH)}).items():
            mine = key == k
            out.share[mine], out.height[mine], out.model[mine] = share, height, model
        if grown is not None and len(xy):
            tall = grown(*np.asarray(xy, dtype=float).T)
            known = np.isfinite(tall)
            low = tall < TREE_M
            if ground is not None:
                low |= _rise(ground, xy) > STEEP_FACE
            bush = known & (tall >= MIN_HEIGHT_M) & low & ~np.isin(key, NOT_BUSH)
            bush[bush] = gmap.growth(np.asarray(xy, dtype=float)[bush]) >= grass.BUSH_M  # not a fence or a kerb
            out.share[known], out.model[known] = np.where(bush, MEASURED_COVER, 0.0)[known], BUSH
            out.height[bush] = np.minimum(tall[bush], MAX_HEIGHT_M)
        return out

    return at


@dataclass
class Shrubs:
    xy: np.ndarray  # (n, 2) region CRS
    z: np.ndarray  # the ground there
    height: np.ndarray
    radius: np.ndarray  # the clump's
    model: np.ndarray  # HEATH, GORSE or BUSH

    def __len__(self) -> int:
        return len(self.z)

    def joined(self, more: Shrubs) -> Shrubs:
        return Shrubs(*(np.concatenate([getattr(self, f.name), getattr(more, f.name)]) for f in fields(self)))

    def subset(self, keep: np.ndarray) -> Shrubs:
        return Shrubs(self.xy[keep], self.z[keep], self.height[keep], self.radius[keep], self.model[keep])


def place(region: shapely.Geometry, cover: Callable[[np.ndarray], Cover], ground: Callable, trees_xy: np.ndarray,
          centre_xy: np.ndarray, s: np.ndarray, rng: np.random.Generator, band: Band = BESIDE) -> Shrubs:
    """Bushes in `region` (within `band`'s reach of the road and clear of everything they must be clear of): a jittered grid
    of candidates, each kept with the chance its cover and distance give it. Over its most in any kilometre, the
    same chances are scaled down until it fits, so what stays is still thickest where it was."""
    from mapcreator.core.scenery import candidates_from_cover

    empty = Shrubs(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int))
    if region.is_empty:
        return empty
    xy = candidates_from_cover(region, rng, band.spacing)
    if not len(xy):
        return empty
    n = len(xy)
    draw, tall, wide = rng.random(n), rng.normal(1.0, HEIGHT_SPREAD, n), rng.normal(1.0, 0.15, n)
    c = cover(xy)
    radius = np.asarray(CLUMP_M)[c.model]
    radius = band.wider * np.where(c.model == BUSH, np.clip(BUSH_SPREAD * c.height, *BUSH_RADIUS_M), radius)
    d, station = cKDTree(centre_xy).query(xy)
    lie, bush = np.ones(n), np.flatnonzero(c.model == BUSH)
    if len(bush):  # a hillside or a cutting is seen face on, and level ground from its edge
        rise = _rise(ground, xy[bush])
        lie[bush] = np.where(rise > STEEP, 1.0, LEVEL_SHARE)
        face = rise > STEEP_FACE  # bare rock behind them, and more of it than its plan
        lie[bush[face]] = FACE_SHARE * np.hypot(1.0, np.minimum(rise[face], 2.0))
        road = centre_xy[station[bush]]
        lie[bush[ground(*xy[bush].T) < ground(*road.T) - BELOW_M]] *= band.below
        # As narrow as `settle` lets it stand.
        fits = 0.75 * treefx.MANUKA_SKIRT * c.height[bush] / (FOOT * np.maximum(rise, 0.1))
        radius[bush] = np.maximum(np.minimum(radius[bush], fits), 0.7 * BUSH_RADIUS_M[0])
    chance = np.minimum(c.share * lie * band.spacing ** 2 / (np.pi * radius ** 2), 1.0) * band.weight(d)
    ok = draw < chance
    if ok.any() and len(trees_xy):
        ok[ok] = cKDTree(trees_xy).query(xy[ok], distance_upper_bound=TRUNK_CLEAR_M)[0] >= TRUNK_CLEAR_M
    idx = np.flatnonzero(ok)
    if not len(idx):
        return empty
    z = np.asarray(ground(xy[idx, 0], xy[idx, 1]), float)
    idx, z = idx[np.isfinite(z)], z[np.isfinite(z)]
    order = draw[idx] / chance[idx]
    stays = np.ones(len(idx), bool)
    for mine, budget in kilometre_budgets(xy[idx], centre_xy, s, band.per_km):
        stays[mine[np.argsort(order[mine])[budget:]]] = False
    height = np.clip(c.height * np.clip(tall, 0.5, 1.6), MIN_HEIGHT_M, MAX_HEIGHT_M)
    return Shrubs(xy[idx], z, height[idx], (radius * np.clip(wide, 0.7, 1.3))[idx], c.model[idx]).subset(stays)


def settle(xy: np.ndarray, radius: np.ndarray, reach: np.ndarray, ground: Callable) -> tuple[np.ndarray, np.ndarray]:
    """Bushes on the ground as built (`ground`: its height at points, NaN where there's none): its height under each
    one's middle, where the game stands it, and whether it stays. A clump is far wider than a trunk, so on a slope its
    downhill side hangs over the ground; its model runs `reach` metres down past its base, and where the ground falls
    away further than that, or there's none, it goes."""
    a = np.arange(8) * np.pi / 4
    ring = xy[:, None, :] + (FOOT * radius)[:, None, None] * np.column_stack([np.cos(a), np.sin(a)])[None]
    middle, round_it = ground(xy[:, 0], xy[:, 1]), ground(ring[..., 0], ring[..., 1])
    lowest = np.where(np.isfinite(round_it), round_it, np.inf).min(axis=1)
    return middle, np.isfinite(middle) & (middle - lowest <= reach + FOOT_GAP_M)
