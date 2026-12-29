"""What grows in the woods, hedges, fields and moors of Europe, by OpenStreetMap's land cover
(`providers.osm.land_cover.european_class`): each class's trees (`core.lcdb.Planting`), its ground and its bushes.

Oak, ash, beech, birch and sycamore stand as `species.OAK`; spruce, fir and larch as `species.SPRUCE`; Scots and Corsican
pine as `species.PINE`; willow and alder as `species.WILLOW`. How many of each a wood has, and how thickly bushes stand on a
moor, are round figures of our own: the map doesn't say.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from mapcreator.core import shrubs, species
from mapcreator.core.grass import (BARE, CROP, CROP_GREEN, FOREST, HEATH, MOOR, PASTURE, PASTURE_DRY, ROUGH, SHORT, TUSSOCK,
                                   WET)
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
        families={**dict.fromkeys(TOWN, (D, D, D, D, D, D, D, C)), **dict.fromkeys((GRAZED, PLOUGHED, RIPE, GREEN_CROP), farm),
                  WOOD: wood, BROADLEAVED: (D,), NEEDLELEAVED: planted, MARSH: (W,), SALTMARSH: (W,), BOG: (*wood, P)},
        wild=wood, scrub=(D,), tall_m={W: 20.0}, tall=C, street=species.DECIDUOUS)


# The Alps: spruce with some larch and fir (`species.SPRUCE`), beech and maple among them lower down; the valleys and the
# plateau north of them half and half. `ALPINE_GROUND_OF`: meadows are cut or grazed green all summer, and the high ones,
# short and full of flowers and stones, look much the same (`grass.ALPS`). Alpenrose, juniper and green alder where the map
# says scrub or heath.
ALPINE = replace(planting((C, C, C, C, D), (C,)), families={
    **planting((C, C, C, C, D), (C,)).families, **dict.fromkeys((GRAZED, PLOUGHED, RIPE, GREEN_CROP), (D, D, C))})
FORELAND = planting((D, D, C), (C, C, C, C, P))
ALPINE_BUSHES = {ROUGH: (0.35, 1.5, shrubs.BUSH), HEATH: (0.12, 0.8, shrubs.BUSH)}


# Norway: spruce and pine, with birch (`species.DECIDUOUS`) among them, along the fields and highest up the hills. Juniper, dwarf
# birch and willow on the open fell.
B = species.DECIDUOUS
NORDIC = Planting(
    families={**dict.fromkeys(TOWN, (B, B, B, C, P)), **dict.fromkeys((GRAZED, PLOUGHED, RIPE, GREEN_CROP), (B, B, B, C)),
              WOOD: (C, C, P, P, B), BROADLEAVED: (B,), NEEDLELEAVED: (C, C, P), MARSH: (W, B), SALTMARSH: (B,), BOG: (P, B)},
    wild=(C, C, P, B, B), scrub=(B,), tall_m={B: 18.0}, tall=C, street=B)


# Round the Mediterranean. Pine forest (Aleppo, Calabrian and black pine) as `species.PINE`; golden and holm oak, olive and
# carob as `species.EVERGREEN`; in towns pines, planes and, by the coast, palms as well. Its grass is straw from May to October, and so is
# the ground here: fields, verges and hillsides alike. Low thorny scrub stands thick where the map says scrub, and through
# the heath the map calls garrigue.
E, PALM = species.EVERGREEN, species.PALM_DATE
MEDITERRANEAN_HILLS = Planting(
    families={**dict.fromkeys(TOWN, (E, E, E, species.DECIDUOUS, P)),
              **dict.fromkeys((GRAZED, PLOUGHED, RIPE, GREEN_CROP), (E,)), WOOD: (P, P, P, P, E), BROADLEAVED: (E,),
              NEEDLELEAVED: (P,), MARSH: (W,), SALTMARSH: (E,), BOG: (P,)},
    wild=(P, P, P, P, E), scrub=(E,), tall_m={E: 12.0}, tall=P, street=E)
MEDITERRANEAN = replace(MEDITERRANEAN_HILLS, families={
    **MEDITERRANEAN_HILLS.families, **dict.fromkeys(TOWN, (E, E, E, species.DECIDUOUS, P, PALM))})
DRY_GROUND_OF = {**GROUND_OF, GRAZED: PASTURE_DRY, WILD_GRASS: PASTURE_DRY, GREEN_CROP: CROP, SCRUB: HEATH}
DRY_BUSHES = {HEATH: (0.3, 1.3, shrubs.BUSH), PASTURE_DRY: (0.02, 1.0, shrubs.BUSH)}


def field_crop(shape) -> int:
    """RIPE or GREEN_CROP for a ploughed field, from where it is, so every stage says the same."""
    at = np.floor(np.array(shape.bounds[:2])).astype(np.int64)
    return RIPE if species._unit_hash(at[None].astype(float))[0] < RIPE_SHARE else GREEN_CROP
