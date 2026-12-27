"""OpenStreetMap's towns, villages and hamlets (`place=...` with a name), from the local index (`osm.features`' "place"
kind), for the name signs at their edges (`core.town_names`).

Each is a point near the middle of the place: 1,034 towns, 4,635 villages and 6,755 hamlets in Australia (14 December
2026). Suburbs aren't taken: in South Australia, whose signs are all published, 2 in 100 of them have a sign. Nor are the
127 cities for these signs: `kinds` gives them to who wants them (`core.distance_signs`).
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import shapely

from mapcreator.core.town_names import Place
from mapcreator.providers.osm import features

KIND = "place"
NAMED = ("town", "village", "hamlet")


def everywhere(index_path, kinds: tuple[str, ...]) -> list[Place]:
    """Every place of those kinds in the index (lon/lat). An index built without them raises `index.IndexUnavailable`."""
    from mapcreator.providers.osm import index

    with closing(index._connect(index_path)) as con:
        rules = con.execute("SELECT value FROM meta WHERE key = 'feature_kinds'").fetchone()
        if rules is None or KIND not in json.loads(rules[0]):
            raise index.IndexUnavailable(f"{Path(index_path).name} was built before OSM's places were indexed; rebuild it")
        rows = con.execute("SELECT tags_json, geom FROM features WHERE kind = 'place' ORDER BY id").fetchall()
    out = []
    for tags, geom in rows:
        tags, at = json.loads(tags), shapely.from_wkb(geom)
        if tags.get("name", "").strip() and tags["place"] in kinds:
            out.append(Place(tags["name"].strip(), (at.x, at.y), tags["place"]))
    return out


def query(index_path, bbox: tuple[float, float, float, float], epsg: int, kinds: tuple[str, ...] = NAMED) -> list[Place]:
    """The places in a box (in EPSG:`epsg`). An index built without them raises `index.IndexUnavailable`."""
    return [Place(f.tags["name"].strip(), (f.shape.x, f.shape.y), f.tags["place"])
            for f in features.query(index_path, KIND, bbox, epsg)
            if f.tags.get("name", "").strip() and f.tags["place"] in kinds]
