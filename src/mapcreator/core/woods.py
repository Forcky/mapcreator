"""What grows in the woods, hedges, fields and moors of Europe, by OpenStreetMap's land cover
(`providers.osm.land_cover.european_class`): each class's trees (`core.lcdb.Planting`), its ground and its bushes.

Oak, ash, beech, birch and sycamore stand as `species.OAK`; spruce, fir and larch as `species.SPRUCE`; Scots and Corsican
pine as `species.PINE`; willow and alder as `species.WILLOW`. How many of each a wood has, and how thickly bushes stand on a
moor, are round figures of our own: the map doesn't say.
"""

from __future__ import annotations

import numpy as np

from mapcreator.core import shrubs, species
from mapcreator.core.grass import (BARE, CROP, CROP_GREEN, FOREST, HEATH, MOOR, PASTURE, ROUGH, SHORT, TUSSOCK, WET)
from mapcreator.core.lcdb import TOWN, Planting

BROADLEAVED, NEEDLELEAVED, WOOD = 68, 71, 69
SCRUB, HEATHER, BOG, SALTMARSH, MARSH, PLOUGHED, GRAZED, WILD_GRASS, STONES = 52, 101, 102, 46, 45, 30, 40, 43, 16
D, C, P, W = species.OAK, species.SPRUCE, species.PINE, species.WILLOW
RIPE, GREEN_CROP = 31, 32  # a ploughed field in midsummer: cereals turning gold, and roots, maize or late wheat
RIPE_SHARE = 0.55

GROUND_OF = {
    **dict.fromkeys(TOWN, PASTURE), GRAZED: PASTURE, PLOUGHED: CROP, RIPE: CROP, GREEN_CROP: CROP_GREEN,
    WILD_GRASS: TUSSOCK, HEATHER: HEATH, SCRUB: ROUGH, BOG: MOOR, MARSH: WET, SALTMARSH: SHORT, STONES: BARE,
    **dict.fromkeys((BROADLEAVED, NEEDLELEAVED, WOOD), FOREST),
}
# Gorse, broom, hawthorn and bramble: thick where the map says scrub, here and there through heather, and hardly any in
# hill grass. Heather itself is under half a metre high: it's grass to Grass FX (`grass.EUROPE`), not bushes.
BUSHES = {ROUGH: (0.35, 1.6, shrubs.GORSE), HEATH: (0.03, 1.1, shrubs.GORSE), TUSSOCK: (0.006, 1.1, shrubs.GORSE)}


def planting(wood: tuple[str, ...], planted: tuple[str, ...] = (C, C, C, P)) -> Planting:
    """A country's: `wood`, the trees of a wood nobody has said the leaves of, and `planted`, a conifer plantation's."""
    farm = (D, D, D, D, D, D, D, W)
    return Planting(
        families={**dict.fromkeys(TOWN, (D, D, D, D, C)), **dict.fromkeys((GRAZED, PLOUGHED, RIPE, GREEN_CROP), farm),
                  WOOD: wood, BROADLEAVED: (D,), NEEDLELEAVED: planted, MARSH: (W,), SALTMARSH: (W,), BOG: (*wood, P)},
        wild=wood, scrub=(D,), tall_m={W: 20.0}, tall=C, street=species.DECIDUOUS)


def field_crop(shape) -> int:
    """RIPE or GREEN_CROP for a ploughed field, from where it is, so every stage says the same."""
    at = np.floor(np.array(shape.bounds[:2])).astype(np.int64)
    return RIPE if species._unit_hash(at[None].astype(float))[0] < RIPE_SHARE else GREEN_CROP
