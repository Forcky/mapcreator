"""The tropical north's look: which roads are in savanna country, and which trees stand there and how far apart.

Australia's tropical savannas are open eucalypt country over tall grass, from the Kimberley through the Top End to
Cape York and the north Queensland coast (NVIS's Major Vegetation Group 12 fact sheet). Before this, a road there took
the temperate mainland's look (green pasture and leaf litter under tall southern eucalypts, a forest's worth of them)
or, over the Top End's sandstone, the arid one.

**Which roads** (`is_savanna`): the road is north of SAVANNA_SOUTH_LAT, and within 25 km of it (`landcover.REGION_M`)
savanna subgroups (`COVER`) are at least half of the native vegetation that isn't arid-only, and at least as much as the
arid-only classes. So the rainforest coast round Cairns stays green, and the spinifex and Mitchell grass country keeps
the looks it had.

**The season** is the dry, always: cured, straw-coloured grass. The wet season's green isn't drawn.

**Trees** (`SavannaMap`, over the track's own vegetation map):
- Eucalypts become savanna ones: an open canopy of 10-25 m, and below it a layer of young eucalypts, wattles and other
  small trees of 4-10 m. Where only NVIS types them, most are rough-barked at eye level (Darwin stringybark,
  E. tetrodonta, and Darwin woollybutt, E. miniata, dominate); Queensland's Regional Ecosystems name their own.
- Made-up trees are thinned to the published crown cover. The satellite maps say only "trees here", and a 7 m grid of
  candidates is about 200 trees a hectare, which southern crowns close over. One cover holds for the whole track, from
  the region's mix of subgroups: NVIS's 100 m cells are too coarse to thin trees by place, so they don't.
- Vine thicket, mangrove, paperbark and planted trees keep their own families and spacing.

**Sources**, all CC BY:
- [MVG3], [MVG11], [MVG12]: NVIS fact sheets, © Commonwealth of Australia 2017, CC BY 4.0: extent, species, the crown
  cover of open forest (50-80%) and open woodland (under 20%), open woodland's 6-15 m trees.
- [W16]: Whitley et al. 2016, Biogeosciences 13, 3245, Table 1, CC BY 3.0: canopy heights along the Northern
  Territory's rainfall gradient of 18.9, 12.5, 16.4 and 12.3 m (1,714 down to 850 mm a year).
- [K21]: Remote Sensing 2021, 13(2), 257, CC BY: a hectare in Kakadu with 521 trees; woody cover 40% above 5 m and 19%
  above 10 m.
- [L18]: Remote Sensing 2018, 10(2), 161, CC BY: 2.2 ha at Litchfield with 1,277 trees over 1.5 m, 258 of them over
  10 m, the tallest 25 m; two species over 70% of the basal area.
Numbers marked "estimate" are ours.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from mapcreator import cpus
from mapcreator.core import scenery, species

# Estimate: about where the savannas of the north Queensland coast and the Einasleigh Uplands give way to the brigalow
# country; everything west of there this far south is spinifex, Mitchell grass or acacia, which the shares rule out too.
SAVANNA_SOUTH_LAT = -20.5
MIN_SHARE = 0.5  # of the native vegetation that isn't arid-only (estimate)
# Crown cover by NVIS subgroup, for the subgroups that are savanna in the north.
COVER = {
    # Open forest over grass or shrubs: the foot of open forest's 50-80% [MVG3].
    4: 0.50, 5: 0.50,
    # Tropical eucalypt open forest and woodland over tall annual grass: measured, 40% above 5 m [K21].
    7: 0.40,
    # Woodland: eucalypt over shrubs and over tussock grass, tropical mixed species, paperbark, other. Estimate, between
    # open woodland and the measured 40%.
    8: 0.30, 9: 0.30, 11: 0.30, 15: 0.30, 16: 0.30,
    # Open and low open woodland: under 20% [MVG11].
    19: 0.15, 48: 0.15, 53: 0.15, 79: 0.15,
}
LOW_WOODLANDS = ("MVS18", "MVS19", "MVS53")  # NVIS "low": trees under 10 m, no taller layer
SMOOTH_WOODLANDS = ("MVS10", "MVS18")  # over spinifex: snappy gum and northern white gum
ROUGH_SHARE = 0.75  # of NVIS's savanna eucalypts: the two dominants are over 70% [L18], both rough at eye level
# Of the trees drawn, the share in the lower layer: half the cover above 5 m is under 10 m [K21].
LOW_SHARE = 0.5
# A drawn tree's crown on the ground, averaged over the two layers' models and heights (`tests/test_savanna.py` measures
# it). They're broader than most savanna trees', so matching the cover draws fewer trees than stand there.
CROWN_M2 = 53.0
# How far round a tree its neighbours are counted: about 7 ha, so a clump the canopy map found stays a clump while a
# whole stand is brought down to the cover. At 60 m, sparse Kakadu country (43 trees a hectare) lost a fifth of its trees.
DENSITY_REACH_M = 150.0
EUCALYPTS = (species.DRY_ROUGH, species.DRY_SMOOTH, species.REGROWTH)
THINNED = (*EUCALYPTS, species.WATTLE)

_LOOKUP = np.zeros(256)
for _n, _c in COVER.items():
    _LOOKUP[_n] = _c


def shares(codes: np.ndarray, arid_only: np.ndarray, native: np.ndarray) -> tuple[float, float]:
    """Savanna's share of a region's native vegetation that isn't arid-only, and of all its native vegetation, from its
    NVIS subgroup numbers and which of them are `native` and `arid_only`."""
    sav = np.isin(codes, list(COVER)) & native & ~arid_only
    rest = int((native & ~arid_only).sum())
    return (float(sav.sum() / rest) if rest else 0.0), (float(sav.sum() / native.sum()) if native.any() else 0.0)


def is_savanna(of_rest: float, of_native: float, arid_share: float, lat: float) -> bool:
    return bool(lat > SAVANNA_SOUTH_LAT and of_rest >= MIN_SHARE and of_native >= arid_share)


def crown_cover(codes: np.ndarray) -> float:
    """The region's crown cover: the mean over its savanna cells (`COVER`)."""
    c = _LOOKUP[np.clip(np.asarray(codes, dtype=np.int64), 0, 255)]
    return float(c[c > 0].mean()) if (c > 0).any() else COVER[7]


def trees_per_ha(cover: float) -> float:
    """How many drawn trees a hectare give a crown cover, their crowns overlapping at random."""
    return -np.log(1.0 - cover) * 10_000.0 / CROWN_M2


class SavannaMap:
    """A track's vegetation map (`species.NvisMap`, `species.QldReMap`) in savanna country: its eucalypts as savanna
    trees, and made-up trees thinned to the region's crown `cover`. Everything else is the map's own."""

    def __init__(self, inner, centre_xy: np.ndarray, cover: float):
        self.inner, self.cover = inner, cover
        self._line = cKDTree(np.asarray(centre_xy, dtype=float).reshape(-1, 2))

    def __len__(self) -> int:
        return len(self.inner)

    def __getattr__(self, name: str):
        if name.startswith("__") or name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def families(self, xy: np.ndarray, height: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = self.inner.families(xy, height, where)
        if not len(xy):
            return out
        codes = self.inner.codes(self.inner.at(xy) if where is None else where).astype(str)
        gum = np.isin(out.astype(str), EUCALYPTS)
        rough = out == species.DRY_ROUGH
        by_nvis = np.char.startswith(codes, "MVS")
        # Two draws fixed by where a tree stands, apart from the one that picks its species (`species._unit_hash`).
        bark, layer = species._unit_hash(xy[:, ::-1]), species._unit_hash(xy[:, ::-1] + 517.0)
        rough[by_nvis] = (bark < ROUGH_SHARE)[by_nvis] & ~np.isin(codes[by_nvis], SMOOTH_WOODLANDS)
        low = (layer < LOW_SHARE) | np.isin(codes, LOW_WOODLANDS)
        out[gum & rough] = species.SAVANNA_ROUGH
        out[gum & ~rough] = species.SAVANNA_SMOOTH
        out[gum & low] = species.SAVANNA_LOW
        return out

    def keep_made_up(self, xy: np.ndarray, corridor, rng: np.random.Generator, *, mask_agreed: bool) -> np.ndarray:
        """The map's own answer, then the savanna's trees thinned where they stand closer than its cover: each kept with
        the share that brings the trees round it down to `trees_per_ha`. Further out, where fewer made-up trees are
        drawn (`scenery.band_share`), the trees there are counted as the forest they stand for."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        keep = self.inner.keep_made_up(xy, corridor, rng, mask_agreed=mask_agreed)
        if not len(xy):
            return keep
        thinned = np.isin(self.inner.families(xy, np.zeros(len(xy))).astype(str), THINNED)
        band = scenery.band_share(self._line.query(xy, workers=cpus.count())[0])
        around = np.zeros(int(thinned.sum()))
        for share in np.unique(band[band > 0]):  # a count a band, not lists of neighbours: a long road has 200,000 trees
            around += cKDTree(xy[band == share]).query_ball_point(
                xy[thinned], DENSITY_REACH_M, workers=cpus.count(), return_length=True) / share
        per_ha = around / (np.pi * DENSITY_REACH_M ** 2 / 10_000.0)
        keep[thinned] &= rng.random(int(thinned.sum())) < trees_per_ha(self.cover) / np.maximum(per_ha, 1e-9)
        return keep
