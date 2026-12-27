"""OpenStreetMap's towns, villages and hamlets (`place=...` with a name), from the local index (`osm.features`' "place"
kind), for the name signs at their edges (`core.town_names`).

Each is a point near the middle of the place: 1,034 towns, 4,635 villages and 6,755 hamlets in Australia (14 December
2026). Suburbs aren't taken: in South Australia, whose signs are all published, 2 in 100 of them have a sign.
"""

from __future__ import annotations

from mapcreator.core.town_names import Place
from mapcreator.providers.osm import features

KIND = "place"


def query(index_path, bbox: tuple[float, float, float, float], epsg: int) -> list[Place]:
    """The places in a box (in EPSG:`epsg`). An index built without them raises `index.IndexUnavailable`."""
    return [Place(f.tags["name"].strip(), (f.shape.x, f.shape.y)) for f in features.query(index_path, KIND, bbox, epsg)
            if f.tags.get("name", "").strip()]
