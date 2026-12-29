"""The mapped features the local OSM index keeps by where they are, as shapes: rivers and lakes, and whatever else a
build places from OSM that isn't on a road (index layout 8).

Every kind is one entry in `KINDS`: which tags make an object one, whether it's taken as a point, a line or an area, and
which of its tags are kept. One pass over the extract reads them all, multipolygon relations among them, into one table
(`features`) with one R*Tree, so a new kind needs no table or pass of its own. An index says which kinds it was built
with, and with which rules (`feature_kinds` in its metadata), so one built before a kind was added says so
(`index.IndexUnavailable`) and a build goes on without that kind.

    query(index_path, "water", bbox, epsg)  ->  [Feature(tags, geometry in the metric CRS, OSM type and id), ...]
"""

from __future__ import annotations

import json
import sqlite3
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.core import keep_right
from mapcreator.providers.base import LONLAT_CRS

POINT, LINE, AREA = "point", "line", "area"


@dataclass(frozen=True)
class Kind:
    wants: tuple[tuple[str, str], ...]  # (key, value): an object with any of them is one
    shapes: frozenset[str]  # which of POINT (nodes), LINE (ways) and AREA (closed ways and multipolygons) to take
    tags: tuple[str, ...]  # the tags kept
    # Only what's in one of these boxes (west, south, east, north) is one: for what another map says better elsewhere.
    within: tuple[tuple[float, float, float, float], ...] = ()
    # A closed way is an area where the kind takes areas (unless `area=no`), else a line.

    def matches(self, tags) -> bool:
        return any(tags.get(k) == v for k, v in self.wants)

    def holds(self, bounds: tuple[float, float, float, float]) -> bool:
        """Whether something with these bounds (lon/lat) is in one of the kind's boxes."""
        return not self.within or any(not (bounds[2] < b[0] or bounds[0] > b[2] or bounds[3] < b[1] or bounds[1] > b[3])
                                      for b in self.within)


# What says a thing isn't in the open air on the ground, or isn't there.
_WHERE = ("layer", "level", "location", "indoor", "tunnel", "disused", "abandoned", "construction", "proposed")

NEW_ZEALAND = (166.0, -47.6, 179.0, -34.0)
EUROPE = (-25.0, 34.0, 45.0, 72.0)
AMERICA = (-141.1, 24.0, -52.0, 70.0)  # the United States but for most of Alaska and Hawaii, and Canada

# Adding a kind, or changing one, needs an index rebuilt from the extract before a build finds it.
KINDS: dict[str, Kind] = {
    # Rivers, lakes and dams (`osm.waterways`), and the lines of the rivers.
    "water": Kind((("natural", "water"), ("waterway", "riverbank")), frozenset({AREA}),
                  ("natural", "water", "waterway", "intermittent", "seasonal", "tunnel", "covered")),
    "river": Kind((("waterway", "river"),), frozenset({LINE}),
                  ("waterway", "intermittent", "seasonal", "width", "tunnel", "covered")),
    # Vineyards and orchards (`osm.crops`), rows of trees (`osm.trees`: windbreaks and avenues among them).
    "crop": Kind((("landuse", "vineyard"), ("landuse", "orchard")), frozenset({AREA}),
                 ("landuse", "crop", "trees", "produce", "species", "genus", "leaf_type", "height")),
    "tree_row": Kind((("natural", "tree_row"),), frozenset({LINE}),
                     ("natural", "species", "genus", "leaf_type", "leaf_cycle", "height")),
    # Single trees (`osm.trees`).
    "tree": Kind((("natural", "tree"),), frozenset({POINT}),
                 ("natural", "species", "genus", "taxon", "species:en", "genus:en", "leaf_type", "leaf_cycle", "height",
                  "level", "layer", "indoor", "location")),
    # Tall things seen from the road (`osm.landmarks`): silos, tanks, water towers, wind turbines, masts, lighthouses,
    # windmills, chimneys and mine headframes, with the tags that say how big each is and whether it's still there.
    "landmark": Kind((*(("man_made", v) for v in ("silo", "storage_tank", "water_tank", "water_tower", "tower", "mast",
                                                  "communications_tower", "lighthouse", "windmill", "windpump",
                                                  "chimney", "gasometer", "headframe")),
                      *(("building", v) for v in ("silo", "storage_tank", "water_tower", "windmill", "lighthouse")),
                      ("generator:source", "wind")), frozenset({POINT, AREA}),
                     ("man_made", "building", "power", "generator:source", "generator:method", "generator:type",
                      "generator:output:electricity", "height", "est_height", "min_height", "height:hub", "hub_height",
                      "rotor:diameter", "diameter", "width", "building:levels", "building:part", "building:material",
                      "building:colour", "material", "colour", "roof:shape", "roof:colour", "content", "substance",
                      "tower:type", "tower:construction", "communication:mobile_phone", "communication:radio",
                      "communication:television", "communication:microwave", "manufacturer", "manufacturer:type",
                      "model", "name", "location", "layer", "indoor", "disused", "abandoned", "ruins", "historic",
                      "seamark:type", "seamark:light:height", "start_date")),
    # Petrol stations (`core.canopies`): a point, or the station's ground or building.
    "fuel": Kind((("amenity", "fuel"),), frozenset({POINT, AREA}),
                 ("amenity", "building", "disused", "abandoned", "access", "location", "aeroway", "waterway", "boat")),
    # Car parks (`osm.car_parks`), as areas.
    "car_park": Kind((("amenity", "parking"),), frozenset({AREA}),
                     ("amenity", "parking", "surface", "access", "capacity", "building", "covered", "layer", "location",
                      "disused", "abandoned", "construction", "proposed")),
    # Sports grounds (`osm.sports`), as areas.
    "pitch": Kind((("leisure", "pitch"),), frozenset({AREA}),
                  ("leisure", "sport", "surface", "building", "covered", "indoor", "layer", "location", "disused", "abandoned",
                   "construction", "proposed")),
    # Fences, walls and hedges (`osm.barriers`), as lines; a closed one's own tags say what it's round.
    "barrier": Kind((("barrier", "fence"), ("barrier", "wall"), ("barrier", "hedge")), frozenset({LINE}),
                    ("barrier", "fence_type", "fence:type", "wall", "wall:type", "material", "height", "layer", "location",
                     "tunnel", "bridge", "indoor", "leisure", "amenity", "landuse", "power", "man_made", "noise_barrier",
                     "disused", "abandoned", "proposed", "construction")),
    # Street lights mapped one by one (`osm.street_lamps`).
    "street_lamp": Kind((("highway", "street_lamp"),), frozenset({POINT}),
                        ("highway", "height", "support", "lamp_mount", "lamp_type", "light:count", "location", "layer",
                         "tunnel", "indoor", "disused", "abandoned", "power")),
    # Cities, towns, villages and hamlets (`osm.places`), for the signs with their names.
    "place": Kind((("place", "city"), ("place", "town"), ("place", "village"), ("place", "hamlet")), frozenset({POINT}),
                  ("place", "name", "population")),
    # Kept ahead of what will draw them, so that an index is built again once for them all, and not once for each:
    # railway platforms,
    "platform": Kind((("railway", "platform"),), frozenset({LINE, AREA}),
                     ("railway", "public_transport", "name", "surface", "height", "width", "covered", "shelter", "train", "tram",
                      "light_rail", "area", "bridge", *_WHERE)),
    # guard rails and concrete and wire barriers (`road_barriers`), and retaining walls,
    "road_barrier": Kind((("barrier", "guard_rail"), ("barrier", "jersey_barrier"), ("barrier", "cable_barrier"),
                          ("barrier", "retaining_wall")), frozenset({LINE}),
                         ("barrier", "material", "height", "bridge", *_WHERE)),
    # playgrounds,
    "playground": Kind((("leisure", "playground"),), frozenset({POINT, AREA}),
                       ("leisure", "surface", "access", "covered", "building", *_WHERE)),
    # shelters: a park's, a rest area's, a bus stop's,
    "shelter": Kind((("amenity", "shelter"),), frozenset({POINT, AREA}),
                    ("amenity", "shelter_type", "building", "height", "roof:shape", "roof:colour", "roof:material", "material",
                     "access", *_WHERE)),
    # what stands on a footpath or in a park,
    "street_item": Kind((("amenity", "post_box"), ("amenity", "telephone"), ("amenity", "bench"), ("amenity", "waste_basket"),
                         ("leisure", "picnic_table"), ("man_made", "flagpole"), ("advertising", "billboard")),
                        frozenset({POINT}),
                        ("amenity", "leisure", "man_made", "advertising", "direction", "backrest", "material", "colour", "height",
                         "booth", "covered", "support", "access", *_WHERE)),
    # memorials and monuments,
    "memorial": Kind((("historic", "memorial"), ("historic", "monument")), frozenset({POINT, AREA}),
                     ("historic", "memorial", "memorial:type", "material", "height", "building", *_WHERE)),
    # rest areas and picnic grounds,
    "rest_area": Kind((("highway", "rest_area"), ("tourism", "picnic_site")), frozenset({POINT, AREA}),
                      ("highway", "tourism", "name", "toilets", "drinking_water", "access", *_WHERE)),
    # fixed speed cameras,
    "speed_camera": Kind((("highway", "speed_camera"),), frozenset({POINT}), ("highway", "maxspeed", "direction", *_WHERE)),
    # and beaches, sand, dunes and bare rock.
    "bare_ground": Kind((("natural", "beach"), ("natural", "sand"), ("natural", "dune"), ("natural", "shingle"),
                         ("natural", "scree"), ("natural", "bare_rock")), frozenset({AREA}), ("natural", "surface")),
    # What covers the land in New Zealand, Europe and America (`osm.land_cover`): forest, scrub, swamps and towns. Australia's come
    # from maps of vegetation, and its index leaves these out.
    "land_cover": Kind((("natural", "wood"), ("landuse", "forest"), ("natural", "scrub"), ("natural", "heath"),
                        ("natural", "wetland"), ("landuse", "residential"), ("landuse", "commercial"),
                        ("landuse", "retail"), ("landuse", "industrial")), frozenset({AREA}),
                       ("natural", "landuse", "leaf_type", "leaf_cycle", "wetland"), within=(NEW_ZEALAND, EUROPE, AMERICA)),
    # And the open land in Europe and America, where most of it is mapped: ploughed, mown or grazed, or left as grass and moor.
    "open_land": Kind((("landuse", "farmland"), ("landuse", "meadow"), ("natural", "grassland"), ("natural", "moor"),
                       ("natural", "fell")), frozenset({AREA}), ("natural", "landuse", "crop", "meadow", "grassland"),
                      within=(EUROPE, AMERICA)),
    # Where a road with one lane is wide enough to pass (`osm.passing_places`).
    "passing_place": Kind((("highway", "passing_place"),), frozenset({POINT}), ("highway", "passing_place", "side"),
                          within=(EUROPE, AMERICA)),
}

SCHEMA = """
-- Mapped features by kind (`features.KINDS`).
CREATE TABLE features (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    osm_type TEXT NOT NULL,   -- 'node', 'way' or 'relation'
    osm_id INTEGER NOT NULL,
    tags_json TEXT NOT NULL,  -- the kind's `tags` of its tags
    geom BLOB NOT NULL        -- WKB, lon/lat
);
CREATE VIRTUAL TABLE feature_rtree USING rtree(id, minx, maxx, miny, maxy);
CREATE INDEX feature_places ON features (id) WHERE kind = 'place';  -- a few among millions, wanted from far off
"""


@dataclass(frozen=True)
class Feature:
    tags: dict[str, str]
    shape: shapely.Geometry
    osm_type: str
    osm_id: int


@dataclass(frozen=True)
class _Found:
    kind: str
    osm_type: str
    osm_id: int
    tags: dict[str, str]
    shape: shapely.Geometry  # lon/lat


def _reached(src: Path) -> dict[str, Kind]:
    """The kinds an extract can have, by the box its header gives (Geofabrik's do); all of them where it gives none."""
    import osmium

    with osmium.io.Reader(str(src), osmium.osm.NOTHING) as reader:
        box = reader.header().box()
    if not box.valid():
        return KINDS
    bounds = (box.bottom_left.lon, box.bottom_left.lat, box.top_right.lon, box.top_right.lat)
    return {name: kind for name, kind in KINDS.items() if kind.holds(bounds)}


def _way_shape(kind: Kind, closed: bool, tags) -> str | None:
    """What a way is taken as."""
    if AREA in kind.shapes and closed and tags.get("area") != "no":
        return AREA
    return LINE if LINE in kind.shapes else None


# ----- building -----

def from_osmium(src: Path, locations: str) -> Iterator[_Found]:
    """Every feature of an extract, through pyosmium. Its objects must be in id order, as Geofabrik's are: libosmium
    puts multipolygons together only from a sorted file."""
    import osmium
    import osmium.geom

    wkb = osmium.geom.WKBFactory()
    kinds = _reached(src)
    every = [w for kind in kinds.values() for w in kind.wants]
    areas = [w for kind in kinds.values() if AREA in kind.shapes for w in kind.wants]
    points = [w for kind in kinds.values() if POINT in kind.shapes for w in kind.wants]
    if points:
        for n in (osmium.FileProcessor(str(src), osmium.osm.NODE).with_filter(osmium.filter.TagFilter(*points))):
            if n.location.valid():
                at = (n.location.lon, n.location.lat)
                for name, kind in kinds.items():
                    if POINT in kind.shapes and kind.matches(n.tags) and kind.holds(at + at):
                        yield _found(name, "node", n.id, n.tags, shapely.Point(n.location.lon, n.location.lat))
    fp = (osmium.FileProcessor(str(src))
          .with_locations(locations)
          .with_areas(osmium.filter.TagFilter(*areas))
          .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY | osmium.osm.AREA))
          .with_filter(osmium.filter.TagFilter(*every)))
    for o in fp:
        shape = AREA if o.is_area() else LINE
        for name, kind in kinds.items():
            if not kind.matches(o.tags):
                continue
            if shape == AREA and AREA not in kind.shapes:
                continue
            if shape == LINE and _way_shape(kind, o.is_closed(), o.tags) != LINE:
                continue  # a closed way comes again as the area made from it
            try:
                g = shapely.from_wkb(wkb.create_multipolygon(o) if shape == AREA else wkb.create_linestring(o))
            except Exception:  # noqa: BLE001 - a node outside the extract, or an outline that isn't one: leave it out
                continue
            if not kind.holds(g.bounds):
                continue
            if shape == AREA:
                yield _found(name, "way" if o.from_way() else "relation", o.orig_id(), o.tags, g)
            else:
                yield _found(name, "way", o.id, o.tags, g)


def _found(name: str, osm_type: str, osm_id: int, tags, shape) -> _Found:
    return _Found(name, osm_type, osm_id, {k: tags.get(k) for k in KINDS[name].tags if k in tags}, shape)


def _elements(f) -> Iterator[tuple[ET.Element, dict[str, str]]]:
    events = ET.iterparse(f, events=("start", "end"))
    _, root = next(events)
    for event, el in events:
        if event == "end" and el.tag in ("node", "way", "relation"):
            yield el, {t.get("k"): t.get("v") for t in el.iter("tag")}
            root.clear()


def from_xml(f) -> Iterator[_Found]:
    """The same from an open OSM XML file with its nodes, ways and relations in that order, with the standard
    library."""
    nodes, ways = {}, {}
    for el, tags in _elements(f):
        i = int(el.get("id"))
        mine = [(name, kind) for name, kind in KINDS.items() if kind.matches(tags)]
        if el.tag == "node":
            if el.get("lon") is None or el.get("lat") is None:
                continue
            nodes[i] = tuple(round(float(el.get(k)) * 10_000_000) / 10_000_000 for k in ("lon", "lat"))  # OSM's grid
            for name, kind in mine:
                if POINT in kind.shapes and kind.holds(nodes[i] * 2):
                    yield _found(name, "node", i, tags, shapely.Point(nodes[i]))
        elif el.tag == "way":
            refs = [int(nd.get("ref")) for nd in el.iter("nd")]
            whole = len(refs) > 1 and all(r in nodes for r in refs)
            ways[i] = line = shapely.LineString([nodes[r] for r in refs]) if whole else None
            if line is None:
                continue
            for name, kind in mine:
                shape = _way_shape(kind, line.is_closed and len(refs) > 3, tags)
                if shape is not None and kind.holds(line.bounds):
                    yield _found(name, "way", i, tags, shapely.Polygon(line) if shape == AREA else line)
        elif mine and tags.get("type") == "multipolygon":
            members = [(m.get("role") or "outer", ways.get(int(m.get("ref")))) for m in el.iter("member")
                       if m.get("type") == "way"]
            if any(line is None for _, line in members):
                continue
            outer, inner = (shapely.union_all(shapely.get_parts(shapely.polygonize(
                [line for role, line in members if role == wanted]))) for wanted in ("outer", "inner"))
            shape = outer.difference(inner)
            for name, kind in mine:
                if AREA in kind.shapes and not shape.is_empty and kind.holds(shape.bounds):
                    yield _found(name, "relation", i, tags, shape)


def _rules() -> str:
    """The kinds and their rules, as an index records them."""
    return json.dumps({name: {"wants": ["=".join(w) for w in k.wants], "shapes": sorted(k.shapes),
                              "tags": list(k.tags)} | ({"within": list(k.within)} if k.within else {})
                       for name, k in KINDS.items()}, separators=(",", ":"))


def store(con: sqlite3.Connection, found: Iterator[_Found]) -> dict[str, int]:
    """Write the features into an index being built; how many there were of each kind."""
    con.executescript(SCHEMA)
    counts = dict.fromkeys(KINDS, 0)
    for n, f in enumerate(found, 1):
        x0, y0, x1, y1 = f.shape.bounds
        con.execute("INSERT INTO features VALUES (?, ?, ?, ?, ?, ?)",
                    (n, f.kind, f.osm_type, f.osm_id, json.dumps(f.tags, ensure_ascii=False, separators=(",", ":")),
                     f.shape.wkb))
        con.execute("INSERT INTO feature_rtree VALUES (?, ?, ?, ?, ?)", (n, x0, x1, y0, y1))
        counts[f.kind] += 1
    con.execute("INSERT INTO meta (key, value) VALUES ('feature_kinds', ?)", (_rules(),))
    return counts


# ----- reading -----

def query(index_path, kind: str, bbox: tuple[float, float, float, float], epsg: int) -> list[Feature]:
    """The features of a kind crossing `bbox` (minx, miny, maxx, maxy in EPSG:`epsg`), whole, with their shapes in that
    CRS, in OSM type and id order. An index built without the kind raises `index.IndexUnavailable` (one of
    `roads.INDEX_ERRORS`), and the caller goes on without it until the index is rebuilt."""
    from mapcreator.providers.osm import index

    west, south, east, north = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform_bounds(
        *bbox, densify_pts=21)
    with closing(index._connect(index_path)) as con:
        rules = con.execute("SELECT value FROM meta WHERE key = 'feature_kinds'").fetchone()
        if rules is None or kind not in json.loads(rules[0]):
            raise index.IndexUnavailable(f"{Path(index_path).name} was built before OSM's {kind} features were "
                                         "indexed; rebuild it")
        rows = con.execute(
            "SELECT f.tags_json, f.geom, f.osm_type, f.osm_id FROM feature_rtree r JOIN features f ON f.id = r.id "
            "WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ? AND f.kind = ? "
            "ORDER BY f.osm_type, f.osm_id", (east, west, north, south, kind)).fetchall()
    to_xy = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
    box = shapely.box(*bbox)
    out = []
    for tags_json, blob, osm_type, osm_id in rows:
        g = shapely.transform(shapely.from_wkb(blob), lambda c: np.column_stack(to_xy.transform(*c.T)))
        g = g if g.is_valid else shapely.make_valid(g)
        if g.intersects(box):
            tags = json.loads(tags_json)
            out.append(Feature(keep_right.tags(tags) if keep_right.is_plan(epsg) else tags, g, osm_type, osm_id))
    return out
