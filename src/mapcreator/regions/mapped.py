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

from mapcreator import regions
from mapcreator.config import Settings
from mapcreator.core.lcdb import TUSSOCK_FROM_M, Planting
from mapcreator.core.road_rules import RoadRules
from mapcreator.providers.base import (OSM, OSM_BUILDINGS, OSM_LAND_COVER, OSM_LANDMARKS, OSM_POWER, OSM_WATER,
                                          Attribution)
from mapcreator.providers.copernicus import glo30

log = logging.getLogger(__name__)
CANOPY_KNOWN = 0.97  # of the road, as for the trees (`scenery_stage.CANOPY_KNOWN`)


@dataclass(frozen=True)
class Country:
    key: str
    name: str
    epsg: int
    bbox: tuple[float, float, float, float]  # west, south, east, north (lon/lat)
    fine: Callable[[Settings], list]  # its own heights, the best first, as `NationalElevation` takes them
    credits: tuple[Attribution, ...]  # theirs
    rules: RoadRules
    planting: Planting
    height_datum: str
    rough_from_m: float = TUSSOCK_FROM_M  # open land no map says anything of is farmed below this and wild from it
    rail_rise_m: float = 0.76  # a platform's height above the rails
    canopy: Callable[[Settings], object] | None = None
    more: dict = field(default_factory=dict, hash=False)  # anything else of `regions.Region`


def region(country: Country) -> regions.Region:
    epsg = country.epsg
    r = regions
    return r.Region(**{
        **dict(
            key=country.key, name=country.name, epsg=epsg, bbox=country.bbox, country=country.name,
            height_datum=country.height_datum, rules=country.rules,
            elevation=lambda settings: _elevation(country, settings), attributions=(OSM, *country.credits),
            far_heights=lambda settings, epsg, overview: (glo30.Glo30(settings.cache_dir, epsg, overview=overview),
                                                          glo30.ATTRIBUTION),
            canopy=country.canopy, building_records=lambda bbox, settings: _building_records(bbox, epsg, settings),
            buildings=lambda bbox, settings: _footprints(bbox, epsg, settings), buildings_attribution=OSM_BUILDINGS,
            petrol_stations=r._osm_petrol_stations(epsg), car_parks=r._osm_car_parks(epsg),
            sports_grounds=r._osm_sports_grounds(epsg), playgrounds=r._osm_playgrounds(epsg), sand=r._osm_sand(epsg),
            street_items=r._osm_street_items(epsg), platforms=r._osm_platforms(epsg, rail_rise_m=country.rail_rise_m),
            streets=r._osm_streets(epsg), paths=r._osm_paths(epsg), fences=r._osm_fences(epsg),
            road_barriers=r._osm_road_barriers(epsg), mapped_trees=r._osm_trees(epsg),
            power=r._osm_power(epsg), power_attribution=OSM_POWER, traced_lights=r._osm_street_lights(epsg),
            vegetation=lambda xy, reach_m, settings: _vegetation(country, xy, settings),
            grass=lambda xy, reach_m, settings, elevation=None: _grass(country, xy, settings, elevation),
            waterways=r._osm_waterways(epsg, australian=False), waterways_attribution=OSM_WATER,
            landmarks=lambda bbox, settings: r._osm_landmarks(bbox, settings, epsg),
            landmarks_attributions={"OpenStreetMap": OSM_LANDMARKS}),
        **country.more})


def _elevation(country: Country, settings: Settings):
    from mapcreator.providers.ga.dem_5m import NationalElevation

    return NationalElevation(settings.cache_dir, country.epsg, fines=country.fine(settings),
                             coarse=glo30.Glo30(settings.cache_dir, country.epsg), coarse_credit=glo30.ATTRIBUTION)


def _building_records(bbox: tuple, epsg: int, settings: Settings) -> list:
    if not settings.osm_index:
        return []
    from mapcreator.core import measured_buildings
    from mapcreator.providers.osm import index

    return [replace(b, source="") for b in
            measured_buildings.combine([], index.building_records(settings.osm_index, bbox, epsg))]


def _footprints(bbox: tuple, epsg: int, settings: Settings) -> list:
    from mapcreator.core.buildings import Footprints

    return Footprints(_building_records(bbox, epsg, settings))


def _land_cover(country: Country, centre_xy, settings: Settings) -> list | None:
    """OpenStreetMap's land cover out to the ground's reach, for the trees and the ground alike; None where it can't be read."""
    from mapcreator.core import reach, speed_zones
    from mapcreator.providers.osm import land_cover
    from mapcreator.providers.osm.roads import INDEX_ERRORS

    if not settings.osm_index:
        return None
    boxes = speed_zones.boxes(np.asarray(centre_xy, float), pad=reach.GROUND_M, length=5000.0)
    try:
        return land_cover.areas(settings, boxes, country.epsg, classes=land_cover.european_class,
                                kinds=("land_cover", "open_land"))
    except INDEX_ERRORS as e:
        log.warning("OSM land cover unavailable (%s); trees and ground by height alone", e)
        return None


def _vegetation(country: Country, centre_xy, settings: Settings):
    from mapcreator.core.lcdb import PASTURE_CODE, LcdbMap

    found = _land_cover(country, centre_xy, settings)
    return LcdbMap(found or [], (OSM_LAND_COVER,) if found else (), elsewhere=PASTURE_CODE, planting=country.planting)


def _grass(country: Country, centre_xy, settings: Settings, elevation):
    from mapcreator.core import woods
    from mapcreator.core.lcdb import ground_map

    found = _land_cover(country, centre_xy, settings)
    if found is None:
        return None
    return ground_map(found, (OSM_LAND_COVER,), elevation, _grown(country, centre_xy, settings), ground_of=woods.GROUND_OF,
                      rough_from_m=country.rough_from_m)


def _grown(country: Country, centre_xy, settings: Settings):
    """How high what grows near the road stands, by the model that places the trees; None where that isn't used."""
    from mapcreator.core import scenery

    canopy, xy = country.canopy(settings) if country.canopy else None, np.asarray(centre_xy, float)
    if canopy is None:
        return None
    try:
        canopy.load_corridor(xy, scenery.TREE_REACH_M + 10)
    except Exception as e:  # noqa: BLE001 - the ground's look, not the road
        log.warning("canopy model unavailable (%s: %s); forest's ground is by the land cover alone", type(e).__name__, e)
        return None
    return canopy.sample if canopy.known(*xy.T).mean() >= CANOPY_KNOWN else None
