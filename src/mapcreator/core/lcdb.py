"""New Zealand's land cover classes (the Land Cover Database's): each tree's family by the class it stands in, and the
ground's. OpenStreetMap's land cover comes in the same classes (`providers.osm.land_cover`), so it does for another
country too, which says what grows in each (`Planting`; `core.woods` is Europe's).

New Zealand's families are the models there are, drawn for Australia, matched to what grows here:
- Southern beech (Nothofagus) stands as `species.RAINFOREST`, whose model is Tasmania's own southern beech. So does the
  rest of the native forest.
- Kānuka, mānuka, matagouri, gorse and the subalpine scrub stand as tea-tree: mānuka is one (Leptospermum scoparium).
- Radiata pine is nine tenths of the planted forest, and it's what a farm's shelter belts are made of too, beside
  macrocarpa (a cypress), poplars and willows. A crown in a paddock takes one of those four, in SHARES of our own
  guessing, as no open map names New Zealand's farm trees.
No class gives a eucalypt. Tree ferns and damp roads aren't placed: their figures were measured in Australian forest.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely

from mapcreator.core import species
from mapcreator.core.grass import (ALPINE, BARE, BRACKEN, BUSH_M, CROP, FOREST, HEATH, PASTURE, ROUGH, SHORT, TEMPERATE,
                                   TUSSOCK, UNKNOWN, WET, GroundMap, Look)

# Class codes, as in the database's own list ("LCDB Class Names and codes").
FARMED = (30, 33, 40, 41, 44)
TOWN = (1, 2, 5)
FARM_TREES = (species.PINE, species.PINE, species.CONIFER, species.DECIDUOUS, species.WILLOW)
TOWN_TREES = (species.DECIDUOUS, species.DECIDUOUS, species.BROADLEAF, species.CONIFER, species.PINE)
FAMILIES = {
    **dict.fromkeys(FARMED, FARM_TREES), **dict.fromkeys(TOWN, TOWN_TREES),
    54: (species.RAINFOREST, species.BLACKWOOD), 69: (species.RAINFOREST,), 70: (species.TEA_TREE,),  # 70: mangroves
    64: (species.PINE,), 71: (species.PINE,), 68: (species.WILLOW, species.DECIDUOUS),
    45: (species.WILLOW,), 46: (species.WILLOW,), 21: (species.WILLOW,), 20: (species.WILLOW,), 10: (species.WILLOW,),
}
SHRUB_M = 7.0  # a crown lower than this, outside forest and towns, is scrub
SCRUB = (species.TEA_TREE,)
NATIVE = (species.RAINFOREST,)  # a taller crown in tussock, scrub or alpine land: the edge of the bush
# A crown taller than this is drawn as a conifer: past it the family's model turns into a gum (`treefx.FAMILY_BANDS`).
TALL_M = {species.RAINFOREST: 35.0, species.BLACKWOOD: 35.0, species.TEA_TREE: 16.0}
CLOSED = (54, 64, 68, 69, 70, 71)  # forest: every crown takes its class's families

GROUND = {
    PASTURE: (*TOWN, 33, 40), CROP: (30,), SHORT: (46,), TUSSOCK: (41, 43, 44), ALPINE: (15,), HEATH: (52, 55, 58, 80, 81),
    ROUGH: (51, 56, 64), BRACKEN: (50,), WET: (45, 47), FOREST: (54, 68, 69, 70, 71),
    BARE: (6, 10, 12, 14, 16, 20, 21, 22),
}
GROUND_OF = {code: key for key, codes in GROUND.items() for code in codes}
WATER = (20, 21, 22)
PASTURE_CODE = 40  # a map of forest and towns only: what's in neither is farmed
# On such a map, open land from here up is tussock. In twelve 6 km squares over Otago, coast to passes (28 Dec 2026), the
# database has no farmed land above 750 m, and tussock or poor grazing (which is drawn as tussock too) over as much of
# the ground as farmland from 600 m to there.
TUSSOCK_FROM_M = 700.0
# Mapped forest lower than this has none of our trees on it (`scenery.CROWN_HEIGHT_M`): bush growing back, as on the
# Remutaka Hill, or pines just planted. A forest's bare floor would show as brown hills, so it's scrub.
LOW_BUSH_M = 4.0
# Land no map has as forest or scrub is under it all the same where three quarters of what's within 14 m is (BUSH_M):
# OpenStreetMap leaves out half the bush beside the Remutaka Hill's road. A garden, a hedge or a row of pines doesn't.
BUSH_SHARE = 0.75
WIDER = np.array([(x, y) for x in np.linspace(-14, 14, 5) for y in np.linspace(-14, 14, 5)])
AROUND = np.array([(x, y) for x in (-5.0, 0.0, 5.0) for y in (-5.0, 0.0, 5.0)])  # where its height is read
NEAR_LOT = 10_000  # how many points' surroundings are read at once


@dataclass(frozen=True)
class Planting:
    """What grows in a country's classes: the families of each, and of a taller and a lower crown on open land."""

    families: dict[int, tuple[str, ...]] = field(default_factory=lambda: FAMILIES, hash=False)
    wild: tuple[str, ...] = NATIVE
    scrub: tuple[str, ...] = SCRUB
    tall_m: dict[str, float] = field(default_factory=lambda: TALL_M, hash=False)
    tall: str = species.CONIFER  # what a crown taller than its family's `tall_m` is
    street: str = species.STREET  # a street tree in a town that nobody named


NEW_ZEALAND = Planting()


Codes = Callable[[np.ndarray], np.ndarray]  # points -> their classes, -1 where one isn't known


class LcdbMap:
    """The land cover round one corridor as the trees' map (what `species.VegetationMap` gives the scenery stage).
    `elsewhere`: the class of a point in no area, -1 where that isn't known, or what gives it for points. With no areas at all the trees still get
    families, by height: no gums grow wild here, and that's what the scenery stage makes of trees without a map."""

    def __init__(self, areas: list[tuple[shapely.Geometry, int]], attributions: tuple = (), elsewhere: int | Codes = -1,
                 planting: Planting = NEW_ZEALAND):
        self.areas, self.attributions, self.planting = areas, attributions, planting
        self.elsewhere = elsewhere if callable(elsewhere) else None
        self._codes = np.append(np.array([k for _, k in areas], dtype=np.int64), -1 if self.elsewhere else elsewhere)  # the last: "in none"

    def __len__(self) -> int:
        return len(self.areas)

    @property
    def street(self) -> str:
        return self.planting.street

    def at(self, xy: np.ndarray) -> np.ndarray:
        """The class each point stands in, `elsewhere` where none is mapped."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        where = np.full(len(xy), -1, dtype=np.int64)
        if len(xy) and len(self.areas):
            polys, points = shapely.STRtree(shapely.points(xy)).query([g for g, _ in self.areas], predicate="intersects")
            where[points[::-1]] = polys[::-1]  # the first, where two meet
        out = self._codes[where]
        if self.elsewhere is not None and (nowhere := where < 0).any():
            out[nowhere] = self.elsewhere(xy[nowhere])
        return out

    def codes(self, where: np.ndarray) -> np.ndarray:
        return np.array([f"LCDB{int(n):02d}" if n >= 0 else "" for n in where], dtype=object)

    def families(self, xy: np.ndarray, height: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        """By the class each tree stands in, drawing among its families by a hash of the tree's position."""
        xy, height = np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(height, dtype=float)
        where = self.at(xy) if where is None else where
        out, u = np.empty(len(xy), dtype=object), species._unit_hash(xy)
        low = height < SHRUB_M
        for code in np.unique(where):
            here = where == code
            open_land = code not in CLOSED and code not in TOWN
            for mine, kinds in ((here & ~(open_land & low), self.planting.families.get(int(code), self.planting.wild)),
                                (here & open_land & low, self.planting.scrub)):
                pick = np.minimum((u[mine] * len(kinds)).astype(int), len(kinds) - 1)
                out[mine] = np.array(kinds, dtype=object)[pick]
        for family, most in self.planting.tall_m.items():
            out[(out == family) & (height >= most)] = self.planting.tall
        return out

    def keep_made_up(self, xy: np.ndarray, corridor, rng, *, mask_agreed: bool) -> np.ndarray:
        return np.ones(len(xy), dtype=bool)

    def height_caps(self, where: np.ndarray) -> np.ndarray:
        """90 m in forest and 45 m elsewhere, as Tasmania's (`species.height_caps`)."""
        return np.where(np.isin(where, CLOSED), species.FOREST_HEIGHT_M, species.OTHER_HEIGHT_M)

    def ferns_per_ha(self, xy: np.ndarray) -> np.ndarray:
        return np.zeros(len(xy))

    def wet_forest(self, xy: np.ndarray) -> np.ndarray:
        return np.zeros(len(xy), dtype=bool)


Heights = Callable[[np.ndarray, np.ndarray], np.ndarray]


class CoverGround(GroundMap):
    """Ground classes by the land cover, with what it doesn't say told by two heights, where they're given: the ground's
    (`elevation`), for a map that leaves open land out, and that of what grows on it (`grown`), for forest with no trees.
    A height that isn't known (NaN) changes nothing."""

    elevation: Heights | None = None
    grown: Heights | None = None
    rough_from_m: float = TUSSOCK_FROM_M
    rough: int = TUSSOCK
    unmapped: Codes | None = None  # the class of land in none of the areas, for a map that leaves out woods and scrub too
    ground_of: dict[int, str] | None = None
    towns: shapely.Geometry | None = None  # whose gardens and houses aren't bush, however thick

    def __len__(self) -> int:
        return len(self.areas) or int(self.unmapped is not None)  # it knows the ground where the map has nothing

    def classes(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = super().classes(xy)
        if self.unmapped is not None and (nowhere := np.flatnonzero(out == UNKNOWN)).size:
            out[nowhere] = [self.ground_of.get(int(k), UNKNOWN) for k in self.unmapped(xy[nowhere])]
        open_land = np.flatnonzero(out == UNKNOWN) if self.elevation is not None else ()
        if len(open_land):
            high = np.isfinite(self.rough_from_m) and self.elevation(*xy[open_land].T) >= self.rough_from_m
            out[open_land] = np.where(high, self.rough, PASTURE)
        if self.grown is None:
            return out
        open_land = np.flatnonzero(np.isin(out, (PASTURE, TUSSOCK, ROUGH)))
        if self.towns is not None:
            open_land = open_land[~shapely.contains_xy(self.towns, *xy[open_land].T)]
        if len(open_land):
            share = self._near(xy[open_land], WIDER, lambda tall: (tall >= BUSH_M).mean(axis=1))
            out[open_land[share >= BUSH_SHARE]] = HEATH  # under tall trees too: it's green there
        wild = np.flatnonzero(np.isin(out, (FOREST, HEATH)))
        if len(wild):
            growth = self._around(xy[wild])
            out[wild[(out[wild] == FOREST) & (growth < LOW_BUSH_M)]] = HEATH
            out[wild[growth < BUSH_M]] = ROUGH  # mapped as bush, and only grass and bracken: a road's edge, a clearing
        return out

    def _around(self, xy: np.ndarray) -> np.ndarray:
        """How high what grows round each point stands: the middle of it, so a tree on its own doesn't count."""
        return self._near(xy, AROUND, lambda tall: np.median(tall, axis=1))

    def _near(self, xy: np.ndarray, near: np.ndarray, of: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """What `of` makes of the heights at the places `near` each point (a row a point), a lot of points at a time: a
        long road's ground has a million, and 25 places round each."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = []
        for i in range(0, max(len(xy), 1), NEAR_LOT):
            at = (xy[i:i + NEAR_LOT, None] + near).reshape(-1, 2)
            out.append(of(self.grown(*at.T).reshape(-1, len(near))))
        return np.concatenate(out)


def ground_map(areas: list[tuple[shapely.Geometry, int]], attributions: tuple = (), elevation: Heights | None = None,
               grown: Heights | None = None, *, ground_of: dict[int, int] | None = None,
               rough_from_m: float = TUSSOCK_FROM_M, rough: int = TUSSOCK, look: Look = TEMPERATE,
               unmapped: Codes | None = None) -> GroundMap:
    """The land cover as the ground's classes, in the temperate look (`CoverGround`). A country gives its own classes'
    ground (`ground_of`), from what height its open land is no longer farmed and what it is there, its look, and what
    says the class of land no map has (`unmapped`)."""
    ground_of = GROUND_OF if ground_of is None else ground_of
    out = CoverGround([(g, ground_of.get(k, PASTURE)) for g, k in areas], attributions)
    out.elevation, out.grown, out.rough_from_m, out.rough = elevation, grown, rough_from_m, rough
    out.growth = None if grown is None else out._around
    out.unmapped, out.ground_of = unmapped, ground_of
    towns = [g for g, k in areas if k in TOWN]
    if towns:
        out.towns = shapely.union_all(towns)
        shapely.prepare(out.towns)
    out.look = look
    out.water_areas = [g for g, k in areas if k in WATER]
    return out
