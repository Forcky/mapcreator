"""What covers the land in New Zealand, by OpenStreetMap (ODbL), from the local index.

Most of it is the national map's (LINZ's Topo50), brought into OSM in about 2012 and kept up by its mappers: 67,000 km²
of native forest (`natural=wood`), 16,600 km² of planted (`landuse=forest`, nearly all `leaf_type=needleleaved`) and
17,200 km² of scrub (28 Dec 2026), close to what New Zealand has of each. What's in none of them is open land. The index
keeps it as "land_cover" areas (`features.KINDS`), and river shingle, scree and rock as "bare_ground".

`areas` gives it in the Land Cover Database's classes, so that `core.lcdb` reads either.
"""

from __future__ import annotations

import shapely

from mapcreator.providers.osm import features

NATIVE, EXOTIC, DECIDUOUS, SCRUB, SCATTERED, SWAMP, SALTMARSH, MANGROVE, TOWN, GRAVEL = 69, 71, 68, 52, 56, 45, 46, 70, 1, 16
BARE = ("bare_rock", "scree", "shingle")


def land_class(tags: dict[str, str]) -> int:
    """The Land Cover Database's class for an area's tags."""
    natural, leaves = tags.get("natural"), tags.get("leaf_type")
    if natural in BARE:
        return GRAVEL
    if natural == "wood" or tags.get("landuse") == "forest":
        if tags.get("leaf_cycle") == "deciduous":
            return DECIDUOUS
        planted = natural != "wood" and leaves not in ("broadleaved", "mixed")
        return EXOTIC if planted or leaves == "needleleaved" else NATIVE
    if natural == "wetland":
        return {"mangrove": MANGROVE, "saltmarsh": SALTMARSH}.get(tags.get("wetland"), SWAMP)
    # The national map's "scattered scrub", a paddock with bushes, came in as `natural=heath`.
    return {"scrub": SCRUB, "heath": SCATTERED}.get(natural, TOWN)


def areas(settings, boxes: list[tuple], epsg: int) -> list[tuple[shapely.Geometry, int]]:
    """(shape, class) for what's mapped in the boxes (EPSG:`epsg`), cut to them. Where two overlap the first is what's
    there: the smaller, and a town after everything else. An index from before they were kept raises
    `index.IndexUnavailable` (`features.query`)."""
    if not boxes:
        return []
    zone = shapely.union_all([shapely.box(*b) for b in boxes])
    found = features.query(settings.osm_index, "land_cover", zone.bounds, epsg)
    found += [f for f in features.query(settings.osm_index, "bare_ground", zone.bounds, epsg) if f.tags.get("natural") in BARE]
    out = []
    for f in found:
        code, shape = land_class(f.tags), shapely.intersection(f.shape, zone)
        if shape.area > 0:
            out.append((code == TOWN, f.shape.area, f.osm_type, f.osm_id, shape, code))
    return [(shape, code) for *_, shape, code in sorted(out, key=lambda a: a[:4])]
