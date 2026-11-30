"""The mainland's ground classes (`core.grass`) from national rasters: NVIS 7.0's vegetation subgroups for the class,
ABARES' land use (CLUM) on cleared land, ESA WorldCover at 10 m, and the DEM.

Tasmania's classes come from TASVEG's polygons (`grass.GroundMap`). Outside Tasmania there's no map that good, so a
class is worked out per point from what each raster says there, by these rules, in order (`classify`):

1. **NVIS subgroup -> class** (`NVIS_CLASS`): 85 subgroups onto Tasmania's classes and the mainland's own
   (spinifex, saltbush, red scrub, mulga, salt, heath).
2. **The look.** A track is arid when the arid-only classes (`ARID_ONLY`) are at least ARID_SHARE of the native
   vegetation in NVIS cells within REGION_M of its road (`arid_share`); then forest, woodland, heath, bare ground
   and pasture take their red-ground forms (`ARID_FORMS`). The test is regional on purpose: a cleared, pastoral
   corridor in the Flinders Ranges is still semi-arid country.
3. **Land use** (CLUM, ALUM v8 codes; `land_use`): plantations are forest (or red scrub in the arid look)
   wherever they are. On NVIS's cleared, regrowth or unknown cells, cropping is crop; pasture, horticulture, land in
   transition, farm infrastructure, rural residential and utilities are pasture; urban residential is pasture, or
   grassy woodland where WorldCover sees trees (the Dandenong Ranges' villages). Transport (570-579) and services and
   recreation (550-559) are ignored: CLUM maps road reserves at 50 m, a tenth to a quarter of a 250 m corridor, and
   a ski resort as recreation; neither says what's on the ground.
4. **NVIS "cleared" under bush:** where NVIS says cleared, WorldCover sees trees and CLUM says conservation or
   native forest (110-229), it's forest: a road reserve generalised into a 100 m cell.
5. **WorldCover at 10 m:** grassland or cropland inside a woody class where CLUM says pasture or crop is a paddock;
   bare is bare ground; herbaceous wetland is wetland; built-up is pasture; water is bare (the water mesh covers it).
   Trees in an open class leave it alone: trees come from the scenery stage.
6. **Gaps** are pasture, as in Tasmania.
7. **Alpine:** tussock, wetland, heath or bare ground at or above ALPINE_FROM_M, and WorldCover's moss and lichen
   up there, are alpine.

Without CLUM (no mirror), steps 3 and 4 are skipped and the classes come from NVIS and WorldCover alone: cleared
land is all pasture. NVIS's cells are 100 m and dominant-type only, so WorldCover and CLUM do the fine work near
the road. MAINLAND_GRASS research (28 Nov 2026) measured these rules on seven roads.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from mapcreator.core import grass
from mapcreator.core.grass import (ALPINE, BARE, BARE_RED, CHENOPOD, CHENOPOD_W, CROP, FOREST, HEATH, HUMMOCK,
                                   HUMMOCK_W, MULGA, PASTURE, PASTURE_DRY, ROUGH, SALT, SCRUB_RED, TUSSOCK, UNKNOWN,
                                   WET, WOODLAND)

WATER = "water"  # NVIS 46 and WorldCover's water: drawn as bare ground under the water mesh

# NVIS 7.0 Major Vegetation Subgroups (extant) by class. 99 (unknown/no data) and anything not named is UNKNOWN.
_NVIS = {
    # Rainforest, wet and dry sclerophyll forest with a shrubby understorey, Callitris, brigalow, other Acacia,
    # Melaleuca and Casuarina forest, low closed forest, mangroves, Leptospermum, tall open forest with ferns.
    FOREST: (1, 2, 3, 4, 6, 8, 11, 12, 13, 14, 15, 16, 26, 28, 40, 47, 53, 54, 58, 60, 62, 74, 75),
    # Open forest and woodland with a grassy or tussock understorey; 59: woodland with herbs, sedges or wet tussock
    # (snow gum at Hotham); 7: tropical savanna (a savanna look is for later); 97: unclassified native.
    WOODLAND: (5, 7, 9, 19, 48, 59, 70, 71, 79, 97),
    TUSSOCK: (34, 35, 36, 37, 64),  # Mitchell grass, blue grass, temperate and other tussock, other grasslands
    WET: (38, 41, 44, 57, 63),  # wet tussock, saline sedgeland, freshwater and aquatic, lignum, sedgelands
    # Heath, Melaleuca shrubland, banksia woodland, sparse shrubland, other shrubland, Acacia shrubland: heath in the
    # temperate look, mulga's red ground in the arid one.
    HEATH: (30, 49, 50, 80, 32, 21, 25),
    HUMMOCK: (33,),  # hummock grassland: spinifex
    HUMMOCK_W: (10, 18, 23, 27, 51, 52, 66, 72),  # each "... with hummock grass"
    CHENOPOD: (31, 39, 93),  # saltbush and bluebush, mixed chenopod and samphire, modified chenopod
    CHENOPOD_W: (22, 56, 65, 73),  # each "... with chenopods"
    SCRUB_RED: (29, 55, 68, 69),  # mallee with a shrubby understorey
    MULGA: (20, 24, 45, 61, 67),  # mulga and Acacia with sparse tussock; mallee with tussock
    ROUGH: (90, 91, 92),  # regrowth
    BARE: (17, 42),  # rock and fjaeldmark, naturally bare
    SALT: (43,),  # salt lakes
    WATER: (46,),
    PASTURE: (98,),  # cleared, non-native vegetation, buildings
}
NVIS_CLASS = {v: k for k, vs in _NVIS.items() for v in vs}
_NVIS_LOOKUP = np.full(256, UNKNOWN, dtype=object)
for _v, _k in NVIS_CLASS.items():
    _NVIS_LOOKUP[_v] = _k

# The look (`grass.LOOKS`): arid where these are at least ARID_SHARE of the native vegetation within REGION_M.
ARID_ONLY = frozenset({HUMMOCK, HUMMOCK_W, CHENOPOD, CHENOPOD_W, SCRUB_RED, MULGA, SALT})
ARID_SHARE = 0.25
REGION_M = 25_000.0
REGION_STEP_M = 500.0  # the region is sampled on a grid this fine
ARID_FORMS = {FOREST: SCRUB_RED, WOODLAND: MULGA, HEATH: MULGA, BARE: BARE_RED, PASTURE: PASTURE_DRY}
ALPINE_FROM_M = 1300.0
ALPINE_FROM = (TUSSOCK, WET, HEATH, BARE)
WOODY = (FOREST, WOODLAND, SCRUB_RED, MULGA)

# ESA WorldCover 10 m v200 classes.
WC_TREE, WC_SHRUB, WC_GRASS, WC_CROP, WC_BUILT, WC_BARE = 10, 20, 30, 40, 50, 60
WC_SNOW, WC_WATER, WC_WETLAND, WC_MANGROVE, WC_MOSS = 70, 80, 90, 95, 100

# What CLUM's land use says about the ground (`land_use`).
USE_CROP, USE_PASTURE, USE_TOWN, USE_PLANTATION, USE_NATIVE = "crop", "pasture", "town", "plantation", "native"


def nvis_classes(codes: np.ndarray) -> np.ndarray:
    """The class of each NVIS subgroup number (UNKNOWN for 99, no data and anything unnamed)."""
    c = np.asarray(codes, dtype=np.int64)
    return _NVIS_LOOKUP[np.clip(c, 0, 255)]


def land_use(codes: np.ndarray) -> np.ndarray:
    """What CLUM's ALUM v8 codes say about the ground: USE_CROP, USE_PASTURE, USE_TOWN, USE_PLANTATION,
    USE_NATIVE (conservation and native forest, 110-229), or "" (transport, services and recreation, water, no
    data: nothing about the ground)."""
    c = np.asarray(codes, dtype=np.int64)
    out = np.full(c.shape, "", dtype=object)

    def within(*ranges):
        return np.logical_or.reduce([(c >= lo) & (c <= hi) for lo, hi in ranges])

    out[within((110, 229))] = USE_NATIVE
    out[within((310, 314), (410, 414))] = USE_PLANTATION
    out[within((330, 339), (430, 439))] = USE_CROP
    # Pasture, horticulture and land in transition; farm infrastructure, intensive uses and rural residential;
    # utilities. Not 550-559 (services and recreation) nor 570-579 (transport).
    out[within((320, 329), (340, 369), (420, 429), (440, 469), (510, 539), (542, 549), (560, 569))] = USE_PASTURE
    out[within((540, 541))] = USE_TOWN
    return out


def arid_share(codes: np.ndarray) -> float:
    """The arid-only classes' share of the native vegetation among NVIS subgroup numbers (a region's sample)."""
    k = nvis_classes(codes)
    native = ~np.isin(k, [PASTURE, UNKNOWN, WATER])
    return float(np.isin(k[native], list(ARID_ONLY)).mean()) if native.any() else 0.0


def is_arid(share: float) -> bool:
    return share >= ARID_SHARE


def classify(nvis: np.ndarray, worldcover: np.ndarray, elevation: np.ndarray | None = None,
             clum: np.ndarray | None = None, *, arid: bool = False) -> np.ndarray:
    """Each point's class key (`grass.BY_KEY`) from what each source says there (module docstring): NVIS subgroup
    numbers, WorldCover classes, heights (or None: no alpine), and CLUM's ALUM codes (or None: no land use)."""
    base = nvis_classes(nvis)
    wc = np.asarray(worldcover, dtype=np.int64)
    k = base.copy()
    if arid:
        for a, b in ARID_FORMS.items():
            k[k == a] = b
    pasture, forest = (PASTURE_DRY, SCRUB_RED) if arid else (PASTURE, FOREST)
    lu = land_use(clum) if clum is not None else np.full(len(k), "", dtype=object)
    if clum is not None:
        k[lu == USE_PLANTATION] = forest
        cleared = np.isin(base, [PASTURE, ROUGH, UNKNOWN])
        k[cleared & (lu == USE_CROP)] = CROP
        k[cleared & (lu == USE_PASTURE)] = pasture
        town = cleared & (lu == USE_TOWN)
        k[town] = np.where(wc[town] == WC_TREE, MULGA if arid else WOODLAND, pasture)
        k[(base == PASTURE) & (wc == WC_TREE) & (lu == USE_NATIVE)] = forest
        paddock = np.isin(k, WOODY) & np.isin(wc, (WC_GRASS, WC_CROP)) & np.isin(lu, [USE_PASTURE, USE_CROP])
        k[paddock] = np.where(lu[paddock] == USE_CROP, CROP, pasture)
    k[(wc == WC_BARE) & (k != SALT)] = BARE_RED if arid else BARE
    k[wc == WC_WETLAND] = WET
    k[wc == WC_BUILT] = pasture
    k[k == UNKNOWN] = pasture
    k[(k == WATER) | (wc == WC_WATER)] = BARE_RED if arid else BARE
    if elevation is not None:
        high = np.nan_to_num(np.asarray(elevation, dtype=float), nan=-1e9) >= ALPINE_FROM_M
        k[high & (np.isin(k, ALPINE_FROM) | (wc == WC_MOSS))] = ALPINE
    return k


Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


class RasterGroundMap(grass.GroundMap):
    """Ground classes over a mainland corridor, from samplers of each source (x, y in the region's CRS -> values):
    `nvis` (subgroup numbers), `worldcover` (classes), `elevation` (heights) and `clum` (ALUM codes), each but NVIS
    optional. The class at a point is `classify`'s; `materials` is `GroundMap`'s (warped edges, far forest as
    canopy)."""

    def __init__(self, nvis: Sampler, *, worldcover: Sampler | None = None, elevation: Sampler | None = None,
                 clum: Sampler | None = None, arid_share: float = 0.0, attributions: tuple = (),
                 notes: tuple[str, ...] = ()):
        super().__init__([], attributions=attributions)
        self.nvis, self.worldcover, self.elevation, self.clum = nvis, worldcover, elevation, clum
        self.arid_share = arid_share
        self.look = grass.ARID if is_arid(arid_share) else grass.TEMPERATE
        self.notes = tuple(notes)  # what was missing, for grass.json

    def __len__(self) -> int:
        return 1  # never empty: every point has a class

    def classes(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            return np.full(0, UNKNOWN, dtype=object)
        x, y = xy[:, 0], xy[:, 1]
        wc = self.worldcover(x, y) if self.worldcover is not None else np.zeros(len(xy), dtype=np.int64)
        return classify(self.nvis(x, y), wc, self.elevation(x, y) if self.elevation is not None else None,
                        self.clum(x, y) if self.clum is not None else None, arid=self.look is grass.ARID)


def region_points(centre_xy: np.ndarray, reach_m: float = REGION_M, step_m: float = REGION_STEP_M) -> np.ndarray:
    """Points on a `step_m` grid within `reach_m` of the centreline: where `arid_share` samples NVIS."""
    from scipy.spatial import cKDTree

    xy = np.asarray(centre_xy, dtype=float).reshape(-1, 2)
    line = np.vstack([xy[::max(1, len(xy) // 2000)], xy[-1:]])  # a few thousand points: metres off at 25 km
    (x0, y0), (x1, y1) = line.min(axis=0) - reach_m, line.max(axis=0) + reach_m
    gx, gy = np.meshgrid(np.arange(x0, x1, step_m) + step_m / 2, np.arange(y0, y1, step_m) + step_m / 2)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    d = cKDTree(line).query(pts, distance_upper_bound=reach_m)[0]
    return pts[d <= reach_m]
