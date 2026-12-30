"""New Zealand, as a trial: a job file can build a road there (`regions.job_region`), and the service doesn't offer it.

- Heights: LINZ's national 1 m LiDAR where it holds the whole road, over its 8 m model from contours, which also draws the
  land seen from kilometres off (`providers.linz.heights`).
- Trees one by one from the same LiDAR (`providers.linz.canopy`), or ESA WorldCover's where it has gaps. What kind each
  is, and the ground's look, come from the Land Cover Database (`providers.landcare.lcdb`) in Otago, all there's a copy
  of, and elsewhere from OpenStreetMap's forest, scrub, swamps and towns (`providers.osm.land_cover`). One or the other
  for a road, never both.
- Buildings and land parcels are LINZ's, with OpenStreetMap's heights and levels for the buildings. Where LINZ's buildings
  can't be reached, OpenStreetMap's stand in for all of them: it holds about three in four.
- Speed limits are the National Speed Limit Register's (`providers.nzta.speed_limits`), over OpenStreetMap's.
- LINZ's buildings and parcels, the speed limits and Otago's land cover are read from one local file (`nz_records` in the
  settings, `providers.nz_records`). Without one no build asks for them, and OpenStreetMap stands in.
- Everything else mapped is OpenStreetMap's, as on Australia's mainland.

What was measured in Australian streets isn't made up here: driveways, fences between houses, letterboxes, solar panels,
and signs with towns' names, distances and school hours. `docs/new-zealand.md` lists the rest.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from mapcreator import regions
from mapcreator.config import Settings
from mapcreator.core.road_rules import NEW_ZEALAND as RULES
from mapcreator.providers.base import OSM, OSM_BUILDINGS, OSM_LAND_COVER, OSM_LANDMARKS, OSM_POWER, OSM_WATER
from mapcreator.providers.landcare import lcdb
from mapcreator.providers.linz import buildings, cadastre, heights
from mapcreator.providers.linz.sheets import EPSG
from mapcreator.providers.nzta import speed_limits

log = logging.getLogger(__name__)

# The two main islands and Stewart Island. Not the Chatham Islands, past 180 degrees and off this projection.
BBOX = (166.3, -47.4, 178.7, -34.3)
OSM_ALONE = "OpenStreetMap"  # the source of a building that's OSM's own (`buildings_credits`)


def _elevation(settings: Settings):
    from mapcreator.providers.ga.dem_5m import NationalElevation

    agent = {"user_agent": settings.user_agent}
    return NationalElevation(settings.cache_dir, EPSG, fines=[heights.Lidar1m(settings.cache_dir, **agent)],
                             coarse=heights.Contours8m(settings.cache_dir, **agent),
                             coarse_credit=heights.CONTOURS)


def _far_heights(settings: Settings, epsg: int, overview: int) -> tuple:
    return heights.far(settings.cache_dir, overview, user_agent=settings.user_agent), heights.CONTOURS


def _canopy(settings: Settings):
    from mapcreator.providers.linz.canopy import Canopy

    ground = heights.Lidar1m(settings.cache_dir, user_agent=settings.user_agent)
    return Canopy(settings.cache_dir, ground=ground, user_agent=settings.user_agent)


def _osm_buildings(bbox: tuple, settings: Settings) -> list:
    from mapcreator.core import measured_buildings
    from mapcreator.providers.osm import index

    return [replace(b, source=OSM_ALONE) for b in
            measured_buildings.combine([], index.building_records(settings.osm_index, bbox, EPSG))]


def _building_records(bbox: tuple, settings: Settings) -> list:
    """LINZ's outlines, each with the levels, height and roof shape of the OSM building over it, never OSM's outline; or
    OSM's buildings alone where LINZ's aren't kept or can't be read. One or the other for a box, never both."""
    from mapcreator.core import buildings as bc

    if not settings.nz_records:
        return _osm_buildings(bbox, settings) if settings.osm_index else []
    try:
        out = buildings.records(bbox, EPSG, settings)
    except Exception as e:  # noqa: BLE001 - OpenStreetMap's stand in for them
        if not settings.osm_index:
            raise
        log.warning("LINZ's buildings unavailable (%s: %s); OSM's instead", type(e).__name__, e)
        return _osm_buildings(bbox, settings)
    if settings.osm_index and out:
        from mapcreator.providers.osm import index

        try:
            bc.join_osm(out, index.building_records(settings.osm_index, bbox, EPSG))
        except Exception as e:  # noqa: BLE001 - OSM's heights are a refinement, never a reason to lose the buildings
            log.warning("OSM building heights unavailable (%s: %s)", type(e).__name__, e)
    return out


def _footprints(bbox: tuple, settings: Settings) -> list:
    from mapcreator.core.buildings import Footprints

    return Footprints(_building_records(bbox, settings))


def _parcels(bbox: tuple, settings: Settings) -> list | None:
    return cadastre.lots(bbox, EPSG, settings) if settings.nz_records else None


def _speed_limits(boxes: list[tuple], settings: Settings):
    return speed_limits.areas(boxes, EPSG, settings) if settings.nz_records else None


def _boxes(centre_xy, reach_m: float) -> list[tuple]:
    from mapcreator.core import speed_zones

    return speed_zones.boxes(np.asarray(centre_xy, float), pad=reach_m, length=5000.0)


CANOPY_KNOWN = 0.97  # of the road, as for the trees (`scenery_stage.CANOPY_KNOWN`)
LCDB_HOLDS = 0.97  # of the road, for the Land Cover Database's copy to be used: one that runs out of Otago isn't


def _land_cover(centre_xy, settings: Settings) -> tuple[list, object | None]:
    """The land cover out to the ground's reach, for the trees and the ground alike (one set of questions a build), and
    whose it is; ([], None) where neither map can be read."""
    from mapcreator.core import reach
    from mapcreator.core.lcdb import LcdbMap
    from mapcreator.providers.osm import land_cover
    from mapcreator.providers.osm.roads import INDEX_ERRORS

    boxes = _boxes(centre_xy, reach.GROUND_M)
    try:
        found = lcdb.areas(boxes, settings) if settings.nz_records else []
        if found and (LcdbMap(found).at(centre_xy) >= 0).mean() >= LCDB_HOLDS:
            return found, lcdb.ATTRIBUTION
    except Exception as e:  # noqa: BLE001 - OpenStreetMap's stands in for it
        log.warning("Land Cover Database unavailable (%s: %s); OSM's land cover instead", type(e).__name__, e)
    if settings.osm_index:
        try:
            found = land_cover.areas(settings, boxes, EPSG)
            return found, OSM_LAND_COVER if found else None
        except INDEX_ERRORS as e:
            log.warning("OSM land cover unavailable (%s); trees typed by height alone", e)
    return [], None


def _vegetation(centre_xy, reach_m: float, settings: Settings):
    from mapcreator.core.lcdb import PASTURE_CODE, LcdbMap

    found, credit = _land_cover(centre_xy, settings)
    if credit is None:
        return LcdbMap([])
    return LcdbMap(found, (credit,), elsewhere=PASTURE_CODE if credit is OSM_LAND_COVER else -1)


def _grass(centre_xy, reach_m: float, settings: Settings, elevation=None, race: bool = False, along=None):
    from mapcreator.core.lcdb import ground_map

    found, credit = _land_cover(centre_xy, settings)
    if credit is None:
        return None
    return ground_map(found, (credit,), elevation if credit is OSM_LAND_COVER else None, _grown(centre_xy, settings))


def _grown(centre_xy, settings: Settings):
    """How high what grows near the road stands, by the model that places the trees; None where that isn't used."""
    from mapcreator.core import scenery

    canopy, xy = _canopy(settings), np.asarray(centre_xy, float)
    try:
        canopy.load_corridor(xy, scenery.TREE_REACH_M + 10)
    except Exception as e:  # noqa: BLE001 - the ground's look, not the road
        log.warning("canopy model unavailable (%s: %s); forest's ground is by the land cover alone", type(e).__name__, e)
        return None
    return canopy.sample if canopy.known(*xy.T).mean() >= CANOPY_KNOWN else None


NEW_ZEALAND = regions.Region(
    key="nz", name="New Zealand", epsg=EPSG, bbox=BBOX, elevation=_elevation,
    attributions=(OSM, heights.ATTRIBUTION),
    canopy=_canopy,
    buildings=_footprints,
    buildings_attribution=buildings.ATTRIBUTION, buildings_credits={OSM_ALONE: OSM_BUILDINGS},
    building_records=_building_records,
    petrol_stations=regions._osm_petrol_stations(EPSG),
    car_parks=regions._osm_car_parks(EPSG),
    sports_grounds=regions._osm_sports_grounds(EPSG),
    playgrounds=regions._osm_playgrounds(EPSG),
    sand=regions._osm_sand(EPSG),
    street_items=regions._osm_street_items(EPSG),
    platforms=regions._osm_platforms(EPSG, rail_rise_m=0.68),  # KiwiRail's, but for Auckland's 0.75 m
    streets=regions._osm_streets(EPSG),
    paths=regions._osm_paths(EPSG),
    fences=regions._osm_fences(EPSG),
    road_barriers=regions._osm_road_barriers(EPSG),
    power=regions._osm_power(EPSG), power_attribution=OSM_POWER,
    parcels=_parcels,
    parcels_attribution=cadastre.ATTRIBUTION,
    traced_lights=regions._osm_street_lights(EPSG),
    speed_limits=_speed_limits,
    speed_limits_attributions={"": speed_limits.ATTRIBUTION},
    vegetation=_vegetation,  # credits itself: which map it was, if any
    grass=_grass,
    waterways=regions._osm_waterways(EPSG, australian=False), waterways_attribution=OSM_WATER,
    landmarks=lambda bbox, settings: regions._osm_landmarks(bbox, settings, EPSG),
    landmarks_attributions={"OpenStreetMap": OSM_LANDMARKS},
    far_heights=_far_heights,
    rules=RULES,
    country="New Zealand",
    height_datum="NZVD2016",
    # Both stages hold the 1 m heights of the ground and of what stands on it: 58 km took 4.9 GB with the two side by side,
    # 26 km 2.7 GB (Dec 2026).
    in_turn_km=30.0,
)
