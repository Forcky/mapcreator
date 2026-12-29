"""A country on open data that covers more than one: OpenStreetMap for what's mapped, ESA's and Meta's maps for where trees
stand, Copernicus for the land far off. What such a country gives of its own is `Country`: where it is, its heights, its
rules of the road and what grows there. `regions.britain` was the first.

What was measured in Australian streets isn't made up here: driveways, fences between houses, letterboxes, solar panels,
and signs with towns' names, distances and school hours.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import shapely

from mapcreator import regions
from mapcreator.config import Settings
from mapcreator.core import grass, keep_right, woods
from mapcreator.core.houses import Houses, rows
from mapcreator.core.lcdb import TUSSOCK_FROM_M, Planting
from mapcreator.core.road_rules import RoadRules
from mapcreator.providers.base import (OSM, OSM_BUILDINGS, OSM_CROPS, OSM_LAND_COVER, OSM_LANDMARKS, OSM_POWER, OSM_WATER,
                                          Attribution)
from mapcreator.providers.copernicus import glo30
from mapcreator.providers.mapterhorn import Mapterhorn

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Country:
    key: str
    name: str
    epsg: int  # a UTM zone's
    bbox: tuple[float, float, float, float]  # west, south, east, north (lon/lat)
    # Its own heights, the best first, as `NationalElevation` takes them; that credits the ones a road used.
    fine: Callable[[Settings, int | str], list]  # ...given the CRS the road is built in
    rules: RoadRules
    planting: Callable[[tuple[float, float]], Planting]  # what grows round a road whose middle is at a longitude and latitude
    height_datum: str
    rough_from_m: float = TUSSOCK_FROM_M  # open land no map says anything of is farmed below this and wild from it
    rail_rise_m: float = 0.76  # a platform's height above the rails
    canopy: Callable[[Settings, int | str], object] | None = None  # likewise
    edges: Callable[[tuple[float, float]], tuple[float, float, float, float]] | None = None  # at a longitude and latitude: how
    # many of the field roadsides have a hedge, a wall or a fence, and the share of each (`core.field_edges`)
    drystone: bool = False  # whether a field's walls are of stone laid with no mortar
    houses: Callable[[tuple[float, float]], Houses] | None = None  # how houses look at a longitude and latitude
    look: grass.Look = field(default=grass.EUROPE, hash=False)
    ground_of: dict = field(default_factory=lambda: woods.GROUND_OF, hash=False)  # land cover's class -> the ground's
    bushes: dict = field(default_factory=lambda: woods.BUSHES, hash=False)
    dry: Callable[[tuple[float, float]], bool] | None = None  # where in a country the three above aren't so, its grass being straw
    # all summer (`grass.MEDITERRANEAN`)
    outline: shapely.Polygon | None = field(default=None, hash=False)  # its land, where the box holds another country's too
    more: dict = field(default_factory=dict, hash=False)  # anything else of `regions.Region`


def survey(name: str, credit: Attribution, zoom: int = 16, gaps: shapely.Geometry | None = None
           ) -> Callable[[Settings, int | str], list]:
    """A country's `fine` heights where one survey of 1 m or finer holds all of it but `gaps`, in Mapterhorn's tiles, which
    have a coarser model there and don't say so."""

    def fine(settings: Settings, epsg: int | str) -> list:
        from pyproj import Transformer

        def surveyed(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return ~shapely.contains_xy(gaps, *lonlat.transform(x, y))

        if gaps is not None:
            shapely.prepare(gaps)
            lonlat = Transformer.from_crs(epsg, 4326, always_xy=True)
        return [Mapterhorn(settings.cache_dir, epsg, name=name, zoom=zoom, credit=credit,
                           cover=surveyed if gaps is not None else None, user_agent=settings.user_agent)]

    return fine


def region(country: Country) -> regions.Region:
    if country.rules.right:
        country = replace(country, epsg=keep_right.plan(country.epsg))
    epsg = country.epsg
    r = regions
    return r.Region(**{
        **dict(
            key=country.key, name=country.name, epsg=epsg, bbox=country.bbox, outline=country.outline, country=country.name,
            height_datum=country.height_datum, rules=country.rules,
            elevation=lambda settings: _elevation(country, settings), attributions=(OSM,),
            far_heights=lambda settings, epsg, overview: (glo30.Glo30(settings.cache_dir, epsg, overview=overview),
                                                          glo30.ATTRIBUTION),
            canopy=(lambda settings: country.canopy(settings, epsg)) if country.canopy else None,
            building_records=lambda bbox, settings: _building_records(country, bbox, settings),
            houses=(lambda xy: country.houses(_middle(country, xy))) if country.houses else None,
            buildings=lambda bbox, settings: _footprints(country, bbox, settings), buildings_attribution=OSM_BUILDINGS,
            petrol_stations=r._osm_petrol_stations(epsg), car_parks=r._osm_car_parks(epsg),
            sports_grounds=r._osm_sports_grounds(epsg), playgrounds=r._osm_playgrounds(epsg), sand=r._osm_sand(epsg),
            street_items=r._osm_street_items(epsg), platforms=r._osm_platforms(epsg, rail_rise_m=country.rail_rise_m),
            streets=r._osm_streets(epsg, usual=country.rules.usual), paths=r._osm_paths(epsg),
            fences=lambda bbox, settings: _fences(country, bbox, settings),
            field_edges=(lambda at: _field_edges(country, at)) if country.edges else None,
            road_barriers=r._osm_road_barriers(epsg), passing_places=r._osm_passing_places(epsg),
            mapped_trees=r._osm_trees(epsg),
            power=r._osm_power(epsg), power_attribution=OSM_POWER, traced_lights=r._osm_street_lights(epsg),
            vegetation=lambda xy, reach_m, settings: _vegetation(country, xy, settings),
            grass=lambda xy, reach_m, settings, elevation=None, race=False, along=None: _grass(
                country, xy, settings, elevation),
            farms=lambda xy, reach_m, settings: _farms(country, xy, reach_m, settings),
            waterways=r._osm_waterways(epsg, australian=False), waterways_attribution=OSM_WATER,
            landmarks=lambda bbox, settings: r._osm_landmarks(bbox, settings, epsg),
            landmarks_attributions={"OpenStreetMap": OSM_LANDMARKS}),
        **country.more})


def _elevation(country: Country, settings: Settings):
    from mapcreator.providers.ga.dem_5m import NationalElevation

    return NationalElevation(settings.cache_dir, country.epsg, fines=country.fine(settings, country.epsg),
                             coarse=glo30.Glo30(settings.cache_dir, country.epsg), coarse_credit=glo30.ATTRIBUTION)


def _lonlat(country: Country, x: float, y: float) -> tuple[float, float]:
    from pyproj import Transformer

    return Transformer.from_crs(country.epsg, 4326, always_xy=True).transform(x, y)


def _middle(country: Country, route_xy) -> tuple[float, float]:
    """The longitude and latitude of a road's middle, for what differs from one end of a country to the other."""
    return _lonlat(country, *np.asarray(route_xy, float)[len(route_xy) // 2, :2])


def _stone(country: Country, lonlat: tuple[float, float]) -> tuple[str, bool]:
    """The look of a field's stone wall there ("" for a country without them), and whether its towns are of stone too."""
    from mapcreator.core.mapped_fences import DRYSTONE, DRYSTONE_BUFF

    drystone, stone_towns = DRYSTONE if country.drystone else "", False
    if country.drystone and country.houses:
        walls = country.houses(lonlat).walls
        stone, brick = (sum(share for look, share in walls if look.startswith(of)) for of in ("stone", "brick"))
        stone_towns = stone > brick
        if stone_towns and dict(walls).get("stone_buff", 0.0) > stone / 2:
            drystone = DRYSTONE_BUFF
    return drystone, stone_towns


def _field_edges(country: Country, at: tuple[float, float]):
    from mapcreator.core import field_edges, mapped_fences

    lonlat = _lonlat(country, *at)
    some, hedge, wall, fence = country.edges(lonlat)
    stone = _stone(country, lonlat)[0] or mapped_fences.STONE
    return field_edges.Edges(some, ((mapped_fences.HEDGE, hedge), (stone, wall), (mapped_fences.WIRE, fence)))


def _fences(country: Country, bbox: tuple, settings: Settings) -> list:
    drystone, stone_towns = _stone(country, _lonlat(country, (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))
    return regions._osm_fences(country.epsg, drystone=drystone, stone_towns=stone_towns)(bbox, settings)


def _building_records(country: Country, bbox: tuple, settings: Settings) -> list:
    if not settings.osm_index:
        return []
    from mapcreator.core import measured_buildings
    from mapcreator.providers.osm import index

    found = [replace(b, source="") for b in
             measured_buildings.combine([], index.building_records(settings.osm_index, bbox, country.epsg))]
    return rows(found) if country.houses else found


def _footprints(country: Country, bbox: tuple, settings: Settings) -> list:
    from mapcreator.core.buildings import Footprints

    return Footprints(_building_records(country, bbox, settings))


def _land_cover(country: Country, centre_xy, settings: Settings) -> list | None:
    """OpenStreetMap's land cover out to the ground's reach, for the trees and the ground alike; None where it can't be read."""
    from mapcreator.core import reach, speed_zones
    from mapcreator.providers.osm import land_cover
    from mapcreator.providers.osm.roads import INDEX_ERRORS

    if not settings.osm_index:
        return None
    boxes = speed_zones.boxes(np.asarray(centre_xy, float), pad=reach.GROUND_M, length=5000.0)
    try:
        found = land_cover.areas(settings, boxes, country.epsg, classes=land_cover.european_class,
                                 kinds=("land_cover", "open_land"))
    except INDEX_ERRORS as e:
        log.warning("OSM land cover unavailable (%s); trees and ground by height alone", e)
        return None
    return _farmed(country, np.asarray(centre_xy, float), found, settings)


def _farmed(country: Country, xy: np.ndarray, found: list, settings: Settings) -> list:
    """`landuse=farmland` is ploughed or grazed alike in OpenStreetMap: ESA WorldCover says which, field by field, and a
    ploughed one has a crop (`woods.field_crop`). Grazed, all of them, where that can't be read."""
    from mapcreator.core import reach
    from mapcreator.providers.esa import worldcover

    fields = [i for i, (_, code) in enumerate(found) if code == woods.PLOUGHED]
    if not fields:
        return found
    try:
        cover = worldcover.WorldCover(settings.cache_dir, country.epsg)
        cover.load_corridor(xy, reach.GROUND_M)
        points = [_spots(found[i][0]) for i in fields]
        crop = cover.classes(*np.vstack(points).T) == worldcover.CROP
    except Exception as e:  # noqa: BLE001 - the ground's look, not the road
        log.warning("ESA WorldCover unavailable (%s: %s); farmland is drawn as grass", type(e).__name__, e)
        points, crop = [np.zeros((1, 2)) for _ in fields], np.zeros(len(fields), dtype=bool)
    out, at = list(found), 0
    for i, spots in zip(fields, points):
        ploughed = crop[at:at + len(spots)].mean() >= 0.5
        out[i], at = (found[i][0], woods.field_crop(found[i][0]) if ploughed else woods.GRAZED), at + len(spots)
    return out


def _spots(shape, across: int = 9) -> np.ndarray:
    """Points spread over a field, one at least."""
    x0, y0, x1, y1 = shape.bounds
    t = (np.arange(across) + 0.5) / across
    gx, gy = np.meshgrid(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
    inside = shapely.contains_xy(shape, gx.ravel(), gy.ravel())
    if not inside.any():
        return shapely.get_coordinates(shape.representative_point())
    return np.column_stack([gx.ravel(), gy.ravel()])[inside]


def _vegetation(country: Country, centre_xy, settings: Settings):
    from mapcreator.core.lcdb import PASTURE_CODE, LcdbMap

    found = _land_cover(country, centre_xy, settings)
    return LcdbMap(found or [], (OSM_LAND_COVER,) if found else (), elsewhere=PASTURE_CODE,
                   planting=country.planting(_middle(country, centre_xy)))


def _farms(country: Country, centre_xy, reach_m: float, settings: Settings):
    """Vineyards and orchards, row by row."""
    from mapcreator.core.farm_rows import FarmMap
    from mapcreator.providers.osm import crops
    from mapcreator.providers.osm.roads import INDEX_ERRORS

    if not settings.osm_index:
        return None
    try:
        found = crops.farms(settings.osm_index, shapely.LineString(centre_xy).buffer(reach_m).bounds, country.epsg)
    except INDEX_ERRORS as e:
        log.warning("vineyards and orchards not read from OSM: %s", e)
        return None
    return FarmMap([replace(f, credit=OSM_CROPS) for f in found], (OSM_CROPS,)) if found else None


def _grass(country: Country, centre_xy, settings: Settings, elevation):
    from mapcreator.core.lcdb import ground_map
    from mapcreator.providers.esa import worldcover

    found = _land_cover(country, centre_xy, settings)
    if found is None:
        return None
    look, ground_of, bushes = country.look, country.ground_of, country.bushes
    if country.dry is not None and country.dry(_middle(country, centre_xy)):
        look, ground_of, bushes = grass.MEDITERRANEAN, woods.DRY_GROUND_OF, woods.DRY_BUSHES
    out = ground_map(found, (OSM_LAND_COVER, worldcover.LAND_COVER), elevation, ground_of=ground_of,
                     rough_from_m=country.rough_from_m, look=look)
    out.bushes = bushes
    return out
