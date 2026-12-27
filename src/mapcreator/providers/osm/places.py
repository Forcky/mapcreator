"""OpenStreetMap's towns, villages and hamlets (`place=...` with a name), from the local index (`osm.features`' "place"
kind), for the name signs at their edges (`core.town_names`).

Each is a point near the middle of the place: 1,034 towns, 4,635 villages and 6,755 hamlets in Australia (14 December
2026). Suburbs aren't taken: in South Australia, whose signs are all published, 2 in 100 of them have a sign. Nor are the
127 cities for these signs: `kinds` gives them to who wants them (`core.distance_signs`).

Some of the towns are parts of a city: Canberra's districts ("South Canberra") and what Sydney, Perth and Brisbane have
grown around (Parramatta, Fremantle, Strathpine). `query` leaves out a town as near a city's middle as the city's own
streets reach (`_cities`), and `everywhere`, for the signs that do name such places from afar, only those called after
their city.
"""

from __future__ import annotations

import json
import math
from contextlib import closing
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.core.town_names import Place
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features

KIND = "place"
NAMED = ("town", "village", "hamlet")
PEOPLE_KM2 = 1500.0  # estimated: in a city's streets. Canberra's reach 10 km from its middle so, and Sydney's 32
CITY_PEOPLE = 30_000  # where the map doesn't say how many live there


def km_between(a, b) -> np.ndarray:
    """How far apart points (lon/lat) are, for a few hundred kilometres at most."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.cos(np.radians((a[..., 1] + b[..., 1]) / 2))
    return 111.195 * np.hypot((b[..., 0] - a[..., 0]) * k, b[..., 1] - a[..., 1])


def _all(index_path) -> list[tuple[dict, tuple[float, float]]]:
    """Every place with a name in the index: its tags and where it is (lon/lat)."""
    from mapcreator.providers.osm import index

    with closing(index._connect(index_path)) as con:
        rules = con.execute("SELECT value FROM meta WHERE key = 'feature_kinds'").fetchone()
        if rules is None or KIND not in json.loads(rules[0]):
            raise index.IndexUnavailable(f"{Path(index_path).name} was built before OSM's places were indexed; rebuild it")
        rows = con.execute("SELECT tags_json, geom FROM features WHERE kind = 'place' ORDER BY id").fetchall()
    rows = [(json.loads(tags), shapely.from_wkb(geom)) for tags, geom in rows]
    return [(tags, (at.x, at.y)) for tags, at in rows if tags.get("name", "").strip()]


def _cities(rows) -> list[tuple[str, tuple[float, float], float]]:
    """Each city's name, where it is, and how far its streets reach from there (km), by how many live in it."""
    out = []
    for tags, at in rows:
        if tags["place"] == "city":
            said = tags.get("population", "").replace(",", "").strip()
            people = int(said) if said.isdecimal() else CITY_PEOPLE
            out.append((tags["name"].strip(), at, math.sqrt(people / PEOPLE_KM2 / math.pi)))
    return out


def _part_of(at: tuple[float, float], cities) -> list[str]:
    """The cities whose streets reach that far."""
    return [name for name, middle, reach in cities if km_between(at, middle) < reach]


def everywhere(index_path, kinds: tuple[str, ...]) -> list[Place]:
    """Every place of those kinds in the index (lon/lat), but for a city's own parts called after it, such as South
    Canberra. An index built without them raises `index.IndexUnavailable`."""
    rows = _all(index_path)
    cities = _cities(rows)
    out = [Place(tags["name"].strip(), at, tags["place"]) for tags, at in rows if tags["place"] in kinds]
    return [p for p in out if p.kind != "town" or not any(c in p.name for c in _part_of(p.xy, cities))]


def query(index_path, bbox: tuple[float, float, float, float], epsg: int, kinds: tuple[str, ...] = NAMED) -> list[Place]:
    """The places in a box (in EPSG:`epsg`), but for the towns that are part of a city. An index built without them raises
    `index.IndexUnavailable`."""
    out = [Place(f.tags["name"].strip(), (f.shape.x, f.shape.y), f.tags["place"])
           for f in features.query(index_path, KIND, bbox, epsg)
           if f.tags.get("name", "").strip() and f.tags["place"] in kinds]
    if not any(p.kind == "town" for p in out):
        return out
    cities, lonlat = _cities(_all(index_path)), Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True)
    return [p for p in out if p.kind != "town" or not _part_of(lonlat.transform(*p.xy), cities)]
