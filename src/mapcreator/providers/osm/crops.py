"""OpenStreetMap's vineyards and orchards (ODbL), from the local index: the mainland's, traced paddock by paddock.

ABARES' land use, where the mainland's come from otherwise, has 50 m cells, so its paddocks have stepped edges and two
side by side are one. The index keeps `landuse=vineyard` and `landuse=orchard` areas from layout 8 (`features.KINDS`).
An orchard's `trees=*`, `produce=*` or `crop=*` says what it grows; one without is drawn as fruit trees.
"""

from __future__ import annotations

import shapely

from mapcreator.core import farm_rows
from mapcreator.providers.osm import features

BESIDE_M = 50.0  # one of ABARES' cells: its paddock may be drawn this far off the one OSM traced


def farms(index_path, bbox: tuple[float, float, float, float], epsg: int) -> list[farm_rows.Farm]:
    """The vineyards and orchards crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises
    `index.IndexUnavailable` (`features.query`)."""
    out = []
    for f in features.query(index_path, "crop", bbox, epsg):
        kind = kind_of(f.tags)
        if kind is not None:
            out += [farm_rows.Farm(p, kind) for p in shapely.get_parts(shapely.get_parts(f.shape))
                    if p.geom_type == "Polygon"]
    return out


def kind_of(tags: dict) -> str | None:
    """What an area grows; None for what isn't drawn in rows (`farm_rows.kind_of`)."""
    if tags.get("landuse") == "vineyard":
        return farm_rows.VINES
    grows = next((tags[k] for k in ("trees", "produce", "crop") if tags.get(k)), "")
    return farm_rows.kind_of(440, "" if grows.strip().lower() in ("yes", "fruit", "fruit_trees") else grows)


def beside(coarse: list[farm_rows.Farm], traced: list[farm_rows.Farm]) -> list[farm_rows.Farm]:
    """`coarse` paddocks less what's within BESIDE_M of a `traced` one, which stands for them there."""
    if not traced:
        return coarse
    known = shapely.union_all([f.polygon.buffer(BESIDE_M) for f in traced])
    return [farm_rows.Farm(p, f.kind) for f in coarse for p in shapely.get_parts(f.polygon.difference(known))
            if p.geom_type == "Polygon" and p.area >= farm_rows.MIN_AREA_M2]
