"""OpenStreetMap's passing places on roads with one lane (`highway=passing_place`, ODbL), from the local index
(`features.KINDS`), for `core.passing_places`: 16,811 in Britain (21 Dec 2026), 11,700 of them in Scotland. 433 say which
side of the road they're on."""

from __future__ import annotations

from mapcreator.core.passing_places import Place
from mapcreator.providers.osm import features

KIND = "passing_place"
SIDES = {"left": "L", "right": "R", "both": "LR"}


def side(tags: dict[str, str]) -> str:
    return next((SIDES[tags[k]] for k in ("side", "passing_place") if tags.get(k) in SIDES), "")


def query(index_path, bbox: tuple[float, float, float, float], epsg: int) -> list[Place]:
    """Those in `bbox` (EPSG:`epsg`). An index from before they were kept raises `index.IndexUnavailable`
    (`features.query`)."""
    return [Place((f.shape.x, f.shape.y), side(f.tags)) for f in features.query(index_path, KIND, bbox, epsg)]
