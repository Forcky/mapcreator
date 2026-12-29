"""What covers the land, by OpenStreetMap (ODbL), from the local index: in New Zealand, and in Europe.

Most of New Zealand's is the national map's (LINZ's Topo50), brought into OSM in about 2012 and kept up by its mappers: 67,000 km²
of native forest (`natural=wood`), 16,600 km² of planted (`landuse=forest`, nearly all `leaf_type=needleleaved`) and
17,200 km² of scrub (28 Dec 2026), close to what New Zealand has of each. What's in none of them is open land. The index
keeps it as "land_cover" areas (`features.KINDS`), and river shingle, scree and rock as "bare_ground".

`areas` gives it in the Land Cover Database's classes, so that `core.lcdb` reads either. Europe's go by the same numbers
(`european_class`), with three more for what New Zealand has none of or calls something else: ploughed land, heather and
bog. How much of the open land is mapped varies by country, so what's in no area isn't known there.
"""

from __future__ import annotations

import shapely

from mapcreator.providers.osm import features

NATIVE, EXOTIC, DECIDUOUS, SCRUB, SCATTERED, SWAMP, SALTMARSH, MANGROVE, TOWN, GRAVEL = 69, 71, 68, 52, 56, 45, 46, 70, 1, 16
PLOUGHED, HEATHER, BOG, GRAZED, WILD_GRASS = 30, 101, 102, 40, 43
BARE = ("bare_rock", "scree", "shingle")
MARSH = ("marsh", "reedbed", "fen", "swamp", "wet_meadow")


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


def european_class(tags: dict[str, str]) -> int:
    """The class for an area's tags in Europe. A wood that says nothing of its leaves is EXOTIC (planted) where it's
    `landuse=forest`, else NATIVE: which trees those are is the country's to say (`core.lcdb.Planting`)."""
    natural, use, leaves = tags.get("natural"), tags.get("landuse"), tags.get("leaf_type")
    if natural in BARE:
        return GRAVEL
    if natural == "wood" or use == "forest":
        return {"broadleaved": DECIDUOUS, "needleleaved": EXOTIC, "mixed": NATIVE}.get(
            leaves, NATIVE if natural == "wood" else EXOTIC)
    if natural == "wetland":
        kind = tags.get("wetland")
        return SALTMARSH if kind == "saltmarsh" else SWAMP if kind in MARSH else BOG
    return {"scrub": SCRUB, "heath": HEATHER, "moor": HEATHER, "fell": WILD_GRASS, "grassland": WILD_GRASS}.get(
        natural, {"farmland": PLOUGHED, "meadow": GRAZED}.get(use, TOWN))


def areas(settings, boxes: list[tuple], epsg: int, *, classes=land_class,
          kinds: tuple[str, ...] = ("land_cover",)) -> list[tuple[shapely.Geometry, int]]:
    """(shape, class) for what's mapped in the boxes (EPSG:`epsg`), cut to them. Where two overlap the first is what's
    there: the smaller, and a town after everything else. An index from before they were kept raises
    `index.IndexUnavailable` (`features.query`)."""
    if not boxes:
        return []
    zone = shapely.union_all([shapely.box(*b) for b in boxes])
    found = [f for kind in kinds for f in features.query(settings.osm_index, kind, zone.bounds, epsg)]
    found += [f for f in features.query(settings.osm_index, "bare_ground", zone.bounds, epsg) if f.tags.get("natural") in BARE]
    out = []
    for f in found:
        code, shape = classes(f.tags), shapely.intersection(f.shape, zone)
        if shape.area > 0:
            out.append((code == TOWN, f.shape.area, f.osm_type, f.osm_id, shape, code))
    return [(shape, code) for *_, shape, code in sorted(out, key=lambda a: a[:4])]
