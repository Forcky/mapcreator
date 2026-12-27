"""OpenStreetMap's rows of trees (ODbL), from the local index, for `core.mapped_trees`.

Australia has 56,000 rows, 26,000 km of them (14 Dec 2026), nearly all without a word on what grows there: 6 in 100 say
whether it's broadleaved or needleleaved, and 1 in 1,000 names a genus or a species.
"""

from __future__ import annotations

from mapcreator.core import mapped_trees, species
from mapcreator.providers.osm import features
from mapcreator.providers.osm.barriers import height_m


def trees(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[mapped_trees.Mapped]:
    """The rows crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises `index.IndexUnavailable`
    (`features.query`)."""
    return [mapped_trees.Mapped(f.shape, family(f.tags), height_m(f.tags.get("height")), f.osm_id)
            for f in features.query(settings.osm_index, "tree_row", bbox, epsg) if f.shape.geom_type == "LineString"]


def family(tags: dict) -> str | None:
    """What a tree or a row is, or None where the tags don't say."""
    name = tags.get("species") or tags.get("genus")
    known = species.street_family(name) if name else species.STREET
    if known != species.STREET:
        return known
    if tags.get("leaf_type") == "needleleaved":
        return species.CONIFER
    if tags.get("leaf_cycle") == "deciduous":
        return species.DECIDUOUS
    return None
