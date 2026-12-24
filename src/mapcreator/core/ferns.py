"""Tree ferns under wet forest and rainforest: how many, and where.

No open dataset gives a tree fern's position (a canopy model sees only the top of the forest), so these are estimates,
and ATTRIBUTION.txt says so (`NOTE`). What is known is which forests hold them, and about how many:

- **Tasmania:** trunked ferns per hectare by TASVEG community, from the Tasmanian Tree Fern Management Plan 2022
  (Forest Practices Authority), Table C. A community the table leaves out gets none.
- **Victoria:** the tree-fern cover of each Ecological Vegetation Class in the State's EVC benchmarks (Highlands -
  Southern Fall; Shrubby Wet Forest from the Otway Ranges). A cover becomes a count by the crown's area (`CROWN_M`):
  Wet Forest's 20% is 144 a hectare, against the Tasmanian plan's 150 for the same kind of forest.
- **NSW, Queensland and NVIS:** no counts are published, so a community that says it's cool temperate rainforest or has
  a tree-fern understorey takes the southern figure for it, and one that's only damp takes Damp Forest's. Dry rainforest
  and vine thicket, tropical rainforest and every dry forest get none.

Those are averages over a whole community. Tree ferns crowd into gullies and thin out on ridges, so the count is scaled
by how far the ground sits below what's around it (`gully`), and they stop at `HIGHEST_M`. They grow in shade, so each
stands near a tree the scene already has (`SHADE_M`).

They're placed within `REACH_M` of the road (beyond that the trunks hide them), and at most `MAX_PER_KM`: like every
tree, they cost frame rate most near the road.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import damp

NOTE = ("Tree ferns are modelled: no data source maps them, so their positions and sizes are estimates, placed in the",
        "wet forest and rainforest that the vegetation data above shows.")
REACH_M = 35.0  # from the centreline
MAX_PER_KM = 800.0
SPACING_M = 4.5  # candidates' spacing: up to 494 a hectare
HIGHEST_M = 1000.0  # the Tasmanian plan: sea level to 1,000 m
SHADE_M = 15.0
TRUNK_CLEAR_M = 1.2  # from a tree's trunk
CROWN_M = 2.1  # a crown's radius
# Clear of the road by the trees' own margin and this, as a fern's fronds hang at a windscreen's height.
ROAD_EXTRA_M = 0.5
# A gully: ground this far below the mean height GULLY_RING_M around has 1 + depth / GULLY_DEPTH_M times the ferns.
GULLY_RING_M, GULLY_DEPTH_M, GULLY_RANGE = 50.0, 4.0, (0.2, 2.4)
TRUNK_M = (2.0, 0.9, 0.8, 4.2)  # a trunk's height: mean, spread, lowest, highest

_COOL, _WET, _DAMP = 180.0, 150.0, 72.0  # for maps with no counts of their own
_TASVEG = {180.0: "RMT RCO RMU", 170.0: "NAF NAR", 150.0: "WRE WGL WVI", 105.0: "WOU WOB WOL WOR WBR",
           90.0: "WDU WDB WDL WDR WDA",
           360.0: "RFE"}  # rainforest fernland, where ferns are the canopy: twice rainforest's (estimate)
TASVEG_PER_HA = {code: n for n, codes in _TASVEG.items() for code in codes.split()}
EVC_COVER = {"Cool Temperate Rainforest": 0.25, "Wet Forest": 0.20, "Damp Forest": 0.10, "Riparian Forest": 0.10,
             "Shrubby Wet Forest": 0.10, "Montane Wet Forest": 0.05}
# 1 cool temperate rainforest; 3 "Eucalyptus (+/- tall) open forest with a dense broad-leaved and/or tree-fern
# understorey (wet sclerophyll)"; 6 warm temperate rainforest; 60 tall open forest "with ferns, herbs, sedges...".
NVIS_PER_HA = {1: _COOL, 3: _WET, 6: _DAMP, 60: _DAMP}
_SVTM_CLASS = {"Cool Temperate Rainforests": _COOL, "Northern Warm Temperate Rainforests": _DAMP,
               "Southern Warm Temperate Rainforests": _DAMP}
_FERNY = re.compile(r"\btree[- ]?ferns?\b|\bCyathea\b|\bDicksonia\b|\bfern (?:forest|thicket)s?\b|\bvine[- ]fern\b",
                    re.IGNORECASE)


def tasveg_per_ha(code: str) -> float:
    return TASVEG_PER_HA.get(code, 0.0)


def evc_per_ha(name: str) -> float:
    """By an EVC's name; a mosaic or complex ("Wet Forest/Damp Forest Mosaic") takes its first EVC's."""
    first = name.strip().removeprefix("Mosaic of ").split("/")[0].strip()
    return EVC_COVER.get(first, 0.0) * 10_000.0 / (np.pi * CROWN_M ** 2)


def svtm_per_ha(pct) -> float:
    """By a Plant Community Type's vegetation class, or its name in wet sclerophyll forest ("... Fern ...")."""
    if pct.veg_class in _SVTM_CLASS:
        return _SVTM_CLASS[pct.veg_class]
    wet = pct.formation.startswith("Wet Sclerophyll") and re.search(r"\bfern\b", pct.name, re.IGNORECASE)
    return _DAMP if wet else 0.0


def qld_re_per_ha(r) -> float:
    """By whether a Regional Ecosystem's description names tree ferns, or fern forest or thicket."""
    return _DAMP if r.re1[:1].isdigit() and _FERNY.search(r.description) else 0.0


class EvcFerns:
    """Victoria's EVCs over one corridor (`providers.vic.evc.Evcs`, loaded), ahead of the trees' own map: the EVCs are
    10 m cells where NVIS's are 100 m, and they leave out cleared land, so a garden or a paddock gets no ferns."""

    def __init__(self, evcs, attributions: tuple = ()):
        self._evcs, self.attributions = evcs, attributions
        self._per_ha = {n: evc_per_ha(e.name) for n, e in evcs.table.items()}
        self._wet = [n for n, e in evcs.table.items() if damp.wet_evc(e.name)]

    def ferns_per_ha(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        return by_number(self._evcs.evcs(xy[:, 0], xy[:, 1]), self._per_ha)

    def wet_forest(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is in wet forest or rainforest (`core.damp`)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        return np.isin(self._evcs.evcs(xy[:, 0], xy[:, 1]), self._wet)


def by_number(numbers: np.ndarray, table: dict[int, float]) -> np.ndarray:
    return np.array([table.get(int(n), 0.0) for n in numbers], dtype=float)


def gully(xy: np.ndarray, z: np.ndarray, ground: Callable) -> np.ndarray:
    """How many times its community's average each point holds, by its height against the ground around it."""
    a = np.arange(8) * np.pi / 4
    ring = np.asarray(xy)[:, None, :] + GULLY_RING_M * np.column_stack([np.cos(a), np.sin(a)])[None]
    around = np.asarray(ground(ring[..., 0].ravel(), ring[..., 1].ravel()), float).reshape(-1, 8)
    known = np.isfinite(around)
    mean = np.where(known, around, 0.0).sum(axis=1) / np.maximum(known.sum(axis=1), 1)
    return np.where(known.any(axis=1), np.clip(1 + (mean - z) / GULLY_DEPTH_M, *GULLY_RANGE), 1.0)


@dataclass
class Ferns:
    xy: np.ndarray  # (n, 2) region CRS
    z: np.ndarray  # the ground there
    trunk: np.ndarray  # metres
    crown: np.ndarray  # its crown's radius, against the model's

    def __len__(self) -> int:
        return len(self.z)

    def subset(self, keep: np.ndarray) -> Ferns:
        return Ferns(self.xy[keep], self.z[keep], self.trunk[keep], self.crown[keep])


def kilometre_budgets(xy: np.ndarray, centre_xy: np.ndarray, s: np.ndarray, per_km: float):
    """Each kilometre of road with any of the points `xy` nearest it: their indices, and how many may stand there (a
    share of `per_km` in the last, part kilometre)."""
    if not len(xy):
        return
    _, i = cKDTree(centre_xy).query(xy)
    s = np.asarray(s, float)
    km = np.minimum((s[i] // 1000).astype(int), max(int(np.ceil(s[-1] / 1000)) - 1, 0))
    for k in np.unique(km):
        yield np.flatnonzero(km == k), int(per_km * min(1.0, s[-1] / 1000 - k))


def place(region: shapely.Geometry, per_ha: Callable, ground: Callable, trees_xy: np.ndarray, centre_xy: np.ndarray,
          s: np.ndarray, rng: np.random.Generator) -> Ferns:
    """Ferns in `region` (within REACH_M of the road and clear of everything they must be clear of): a jittered grid of
    candidates, each kept with the chance its community's count (`per_ha`, at points) and its ground give it. Over
    MAX_PER_KM in any kilometre, that kilometre is thinned evenly."""
    from mapcreator.core.scenery import candidates_from_cover

    empty = Ferns(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0))
    if region.is_empty or not len(trees_xy):
        return empty
    xy = candidates_from_cover(region, rng, SPACING_M)
    if not len(xy):
        return empty
    draw, trunk, crown = rng.random(len(xy)), rng.normal(*TRUNK_M[:2], len(xy)), rng.normal(1.0, 0.12, len(xy))
    density = np.asarray(per_ha(xy), float)
    near, _ = cKDTree(trees_xy).query(xy, distance_upper_bound=SHADE_M)
    ok = (density > 0) & (near <= SHADE_M) & (near >= TRUNK_CLEAR_M)
    if not ok.any():
        return empty
    xy, draw, trunk, crown, density = xy[ok], draw[ok], trunk[ok], crown[ok], density[ok]
    z = np.asarray(ground(xy[:, 0], xy[:, 1]), float)
    share = density * SPACING_M ** 2 / 10_000.0 * gully(xy, z, ground)
    keep = np.isfinite(z) & (z <= HIGHEST_M) & (draw < share)
    out = Ferns(xy[keep], z[keep], np.clip(trunk[keep], *TRUNK_M[2:]), np.clip(crown[keep], 0.75, 1.25))
    if not len(out):
        return out
    stays = np.ones(len(out), bool)
    for mine, budget in kilometre_budgets(out.xy, centre_xy, s, MAX_PER_KM):
        if len(mine) > budget:
            stays[rng.choice(mine, len(mine) - budget, replace=False)] = False
    return out.subset(stays)
