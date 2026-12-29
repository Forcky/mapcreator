"""What grows in the woods, hedges and gardens of Europe, by the models there are (`core.lcdb.Planting`).

The models were drawn for Australia. Oak, ash, beech, birch and sycamore stand as `species.DECIDUOUS`, spruce, fir and
larch as `species.CONIFER`, Scots and Corsican pine as `species.PINE`, willow and alder as `species.WILLOW`, and gorse,
hawthorn and other scrub as small trees of the bush kinds. No class gives a eucalypt.
"""

from __future__ import annotations

from mapcreator.core import species
from mapcreator.core.grass import (BARE, CROP, FOREST, HEATH, MOOR, PASTURE, ROUGH, SHORT, TUSSOCK, WET)
from mapcreator.core.lcdb import TOWN, Planting

BROADLEAVED, NEEDLELEAVED, WOOD = 68, 71, 69
SCRUB, HEATHER, BOG, SALTMARSH, MARSH, PLOUGHED, GRAZED, WILD_GRASS, STONES = 52, 101, 102, 46, 45, 30, 40, 43, 16
D, C, P, W, T = (species.DECIDUOUS, species.CONIFER, species.PINE, species.WILLOW, species.TEA_TREE)

GROUND_OF = {
    **dict.fromkeys(TOWN, PASTURE), GRAZED: PASTURE, PLOUGHED: CROP, WILD_GRASS: TUSSOCK, HEATHER: HEATH, SCRUB: ROUGH,
    BOG: MOOR, MARSH: WET, SALTMARSH: SHORT, STONES: BARE, **dict.fromkeys((BROADLEAVED, NEEDLELEAVED, WOOD), FOREST),
}


def planting(wood: tuple[str, ...], planted: tuple[str, ...] = (C, C, C, P)) -> Planting:
    """A country's: `wood`, the trees of a wood nobody has said the leaves of, and `planted`, a conifer plantation's."""
    farm = (D, D, D, D, D, D, D, W)
    return Planting(
        families={**dict.fromkeys(TOWN, (D, D, D, D, C)), **dict.fromkeys((GRAZED, PLOUGHED), farm),
                  WOOD: wood, BROADLEAVED: (D,), NEEDLELEAVED: planted, MARSH: (W,), SALTMARSH: (W,), BOG: (*wood, P)},
        wild=wood, scrub=(D, T), tall_m={T: 8.0, W: 20.0})
