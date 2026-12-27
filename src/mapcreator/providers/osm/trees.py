"""OpenStreetMap's trees and rows of trees (ODbL), from the local index, for `core.mapped_trees`.

Australia has 791,000 trees and 56,000 rows, 26,000 km of them (14 Dec 2026). One tree in nine says its species or genus,
and hardly any row does; one in ten says whether it's broadleaved or needleleaved, and 6 rows in 100.
"""

from __future__ import annotations

import logging

from mapcreator.core import mapped_trees, species
from mapcreator.providers.osm import features, index
from mapcreator.providers.osm.barriers import height_m

log = logging.getLogger(__name__)

NAMES = ("species", "genus", "taxon", "species:en", "genus:en", "taxon:en")
NOT_OUTSIDE = (("indoor", ("no",)), ("level", ("0",)), ("layer", ("0",)), ("location", ("outdoor", "surface")))


def trees(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[mapped_trees.Mapped]:
    """The rows and the single trees in `bbox` (EPSG:`epsg`). An index from before the rows were kept raises
    `index.IndexUnavailable` (`features.query`); one from before the single trees were has the rows alone."""
    found = features.query(settings.osm_index, "tree_row", bbox, epsg)
    try:
        found = found + features.query(settings.osm_index, "tree", bbox, epsg)
    except index.IndexUnavailable as e:
        log.info("no single trees of OSM's: %s", e)
    return [mapped_trees.Mapped(f.shape, family(f.tags), height_m(f.tags.get("height")), f.osm_id) for f in found
            if f.shape.geom_type in ("Point", "LineString") and outside(f.tags)]


def outside(tags: dict) -> bool:
    """Whether it stands on the ground outdoors, not on a roof or in an atrium."""
    return all(k not in tags or tags[k] in ok for k, ok in NOT_OUTSIDE)


def family(tags: dict) -> str | None:
    """What a tree or a row is drawn as, a council's street tree of its name (`species.street_look`), or None where the tags
    don't say."""
    for name in (tags[k] for k in NAMES if tags.get(k)):
        known = species.street_look(name)
        if known != species.STREET:
            return known
    if tags.get("leaf_type") == "palm":
        return species.PALM_FEATHER
    if tags.get("leaf_type") == "needleleaved":
        return species.CONIFER
    if tags.get("leaf_cycle") == "deciduous":
        return species.DECIDUOUS
    return None
