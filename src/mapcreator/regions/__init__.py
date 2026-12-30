"""Which providers serve which part of the map.

Regions are checked in order, best data first:
- Tasmania has 2 m LiDAR elevation, a canopy model, building footprints,
  TasNetworks' transmission lines and towers, and TASVEG's vegetation
  communities, which say what kind of tree each one is and what grows on
  the ground; and, where mirrored, the State roads' speed zones for the
  speed signs (`providers.tas_list.speed_limits`).
- Anywhere else in Australia falls back to national data: GA's 5 m LiDAR DEM where it covers
  the whole road (the populated coast, the Murray-Darling and towns), else GA's ~30 m DEM-S,
  ESA WorldCover trees typed by NSW's State Vegetation Type Map in NSW and NVIS 7.0's
  vegetation subgroups elsewhere when their mirrors are configured, ground classes for the grass
  from NVIS, ABARES' land use and WorldCover when the NVIS mirror is (`core.landcover`), with
  NSW's SVTM and Victoria's EVCs ahead of NVIS in their states when those are mirrored, Victoria's,
  NSW's and WA's speed zones for the speed signs where mirrored (`providers.vic.speed_zones`,
  `providers.nsw.speed_zones`, `providers.wa.speed_zones`), and OSM
  building footprints and power lines when a local OSM index is configured (none without one), Queensland's
  measured building outlines (`providers.building_outlines`) and, where mirrored, Microsoft's outlines where
  neither has a building (`providers.overture.buildings`), and
  Victoria's, Queensland's and New South Wales' land parcels for the footpaths' back edges
  (`providers.parcels`). In the ACT its own speed zones, kerbs, street trees, street lights and land
  parcels are used where mirrored (`providers.act.assets`).
  That region works in the MGA zone of the
  route's mean longitude, so a route may cross a zone boundary (the Great
  Ocean Road crosses 144°E); over a route of tens of kilometres the extra
  scale error is a few parts in 10,000.
- New Zealand (`regions.new_zealand`), and the countries built on data that covers more than one (`regions.mapped`):
  `COUNTRIES`. A service without a country's maps can refuse it:
  `job_region` still knows it then, and `region_for`, which the service asks first, doesn't.

Every stage asks `job_region(job.waypoints)`, so they all agree on the CRS.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import import_module
from typing import Callable

import shapely
from pyproj import Transformer

from mapcreator.config import Settings
from mapcreator.core import keep_right, latin, usual_roads
from mapcreator.core.road_rules import AUSTRALIA as AUSTRALIAN_RULES
from mapcreator.core.road_rules import RoadRules
from mapcreator.providers.base import (LONLAT_CRS, OSM, OSM_BUILDINGS, OSM_CROPS, OSM_LANDMARKS, OSM_POWER, OSM_WATER,
                                          Attribution)

log = logging.getLogger(__name__)

# A DEM coarser than this can't resolve a road's camber or the drop beside it.
FINE_DEM_M = 5.0



@dataclass(frozen=True)
class Region:
    key: str
    name: str
    epsg: int | str  # metric CRS the pipeline works in; in PROJ's words where it's one in a mirror (`core.keep_right.plan`)
    bbox: tuple[float, float, float, float]  # west, south, east, north (WGS84)
    elevation: Callable[[Settings], object]
    attributions: tuple[Attribution, ...]
    # Scenery: individual-crown canopy (or None), and building footprints by bbox (or None).
    canopy: Callable[[Settings], object] | None = None
    buildings: Callable[[tuple, Settings], list] | None = None
    buildings_attribution: Attribution | None = None
    # The same footprints as `core.buildings.Building`s, with what the source says of each (kind, levels, height,
    # roof shape), for the scenery's models; or None, where the scenery takes `buildings` as they are.
    building_records: Callable[[tuple, Settings], list] | None = None
    # The credits of the measured outlines among them, by `Building.source` ("" is `buildings_attribution`'s).
    buildings_credits: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # How the houses look along a route (its points, in `epsg`), as a `core.houses.Houses`, or None: Australia's.
    houses: Callable[[np.ndarray], object] | None = None
    # Petrol stations by bbox (`shapely` points, or the ground or building of each), or None (`core.canopies`).
    petrol_stations: Callable[[tuple, Settings], list] | None = None
    # Car parks by bbox (`core.car_parks.CarPark`s), or None.
    car_parks: Callable[[tuple, Settings], list] | None = None
    # Sports grounds by bbox (`core.sports_grounds.Pitch`es), or None.
    sports_grounds: Callable[[tuple, Settings], list] | None = None
    # Playgrounds by bbox (`core.playgrounds.Playground`s), or None.
    playgrounds: Callable[[tuple, Settings], list] | None = None
    # Benches, bins, post boxes and the like by bbox (`core.street_items.Item`s), or None.
    street_items: Callable[[tuple, Settings], list] | None = None
    # Railway and tram platforms by bbox (`core.platforms.Found`s), or None.
    platforms: Callable[[tuple, Settings], list] | None = None
    # Beaches and other sand by bbox (`core.sand.Sand`s), or None.
    sand: Callable[[tuple, Settings], list] | None = None
    # The streets, driveways and tracks by bbox (`core.streets.Street`s), or None: the look of the ground beside the road.
    streets: Callable[[tuple, Settings], list] | None = None
    # The footpaths and bike paths by bbox, as `core.streets.Street`s too, or None; and whether a street's footpath is
    # asphalt where nobody says (`core.kerbs`): of those OSM has a surface for, 75 to 92 in 100 are concrete in every state
    # but Tasmania, where 56 are asphalt (Dec 2026).
    paths: Callable[[tuple, Settings], list] | None = None
    # A council's footpaths are among them where its mirror has them: the credits of each such `Street.source`, and the
    # area by bbox (one geometry in the region's CRS, or None) they're whole in, where a side with none mapped has none.
    paths_attributions: dict[str, list[Attribution]] = field(default_factory=dict)
    whole_paths: Callable[[tuple, Settings], object] | None = None
    asphalt_footpaths: bool = False
    # Mapped fences, walls and hedges by bbox (`core.mapped_fences.Mapped`s), or None.
    fences: Callable[[tuple, Settings], list] | None = None
    # What stands along a field beside a road at a point (`core.field_edges.Edges`), where the map has none and the region
    # has no land parcels to put paddock fences on; or None, where none is made up.
    field_edges: Callable[[tuple[float, float]], object] | None = None
    # Whether the houses along a kerbed street that have no driveway mapped get one made up (`core.house_drives`).
    house_drives: bool = False
    # Whether neighbouring houses with no fence mapped between them get one made up (`core.yard_fences`).
    yard_fences: bool = False
    # Whether the houses and farms along the road get a letterbox (`core.letterboxes`).
    letterboxes: bool = False
    # Mapped trees and rows of trees by bbox (`core.mapped_trees.Mapped`s), or None: where no canopy model shows them.
    mapped_trees: Callable[[tuple, Settings], list] | None = None
    # Overhead power lines (`core.power.Line`s) by bbox in the region's CRS, or None; one source per region.
    power: Callable[[tuple, Settings], list] | None = None
    power_attribution: Attribution | None = None
    # The land parcels beside the road reserve (`shapely` polygons in the region's CRS) by bbox, or None: the footpath's
    # back edge on a kerbed town road (`core.kerbs`). Without them, footpaths take the standard widths.
    parcels: Callable[[tuple, Settings], list] | None = None
    parcels_attribution: Attribution | None = None
    # What the bridges in a bbox are built of, from a road authority's register, as `core.timber_bridges.styles` takes
    # them; or None. The route's own timber bridges are drawn as timber.
    bridge_register: Callable[[tuple, Settings], list[dict]] | None = None
    bridge_register_attribution: Attribution | None = None
    # The councils' own kerb lines for a list of bboxes (`providers.councils.kerb_lines.KerbLines`), or None: they set
    # where a town road's kerb stands, where they have one (`core.kerbs`). The callable returns None without a mirror.
    kerb_lines: Callable[[list, Settings], object] | None = None
    # A council's street trees for a list of bboxes (`providers.councils.street_trees.StreetTrees`), or None: they stand
    # in the nature strips and footpaths beside that council's own kerbs (`core.street_trees`). The callable returns
    # None without a mirror, or with one that has no trees.
    street_trees: Callable[[list, Settings], object] | None = None
    # A council's footpaths as areas for a list of bboxes (`core.kerbs.Footways`), or None where there are none to be had
    # (`providers.councils.footpaths`).
    footpaths: Callable[[list, Settings], object] | None = None
    # A government's street light columns for a list of bboxes, a row each (e, n, height, arm; metres; then 1 for one
    # on a timber pole, where that's known), or None: they stand at their own places beside the road
    # (`core.street_lights`). The callable returns None without a mirror.
    street_lights: Callable[[list, Settings], object] | None = None
    street_lights_attribution: Attribution | None = None
    # And OSM's, mapped here and there: used where they run along a road (`core.street_lights.with_traced`).
    traced_lights: Callable[[list, Settings], object] | None = None
    # The towns, villages and hamlets by bbox (`core.town_names.Place`s), or None: the names on the signs at their edges.
    places: Callable[[tuple, Settings], list] | None = None
    # The places ahead on a numbered road (`providers.osm.ahead.along`: from where, which way, the road's number), or None:
    # what's on the green distance signs (`core.distance_signs`).
    places_ahead: Callable[[tuple, tuple, str, Settings], list] | None = None
    # The fixed speed cameras beside a route, a line in the region's CRS (`core.road_guide.Camera`s), or None: what the
    # on-screen app warns of.
    speed_cameras: Callable[[object, Settings], list] | None = None
    # Where roads with one lane are wider for two cars to pass, by bbox (`core.passing_places.Place`s), or None.
    passing_places: Callable[[tuple, Settings], list] | None = None
    # Whether a school zone at a place (in the region's CRS) ends with END SCHOOL ZONE (`core.school_zones`): New South
    # Wales' own sign. None: nowhere in the region.
    school_zone_end_signs: Callable[[tuple], bool] | None = None
    # A state's own map of its towns' trees near a centreline (`centre_xy`, `reach_m`, settings), as
    # `core.scenery.MappedTrees` and the source to credit, or None out of its reach. They stand instead of the made-up
    # trees from tree cover where they are (`core.scenery.with_mapped`); the made-up trees stay beyond them.
    town_trees: Callable[..., tuple | None] | None = None
    # A council's retaining walls for a list of bboxes: (`core.retaining_walls.Wall`s, their attributions), or None where
    # there are none to be had; the callable returns None without its mirror.
    retaining_walls: Callable[[list, Settings], object] | None = None
    # The councils' own road widths for a list of bboxes (`providers.councils.road_widths.Width`s), or None where there's
    # no mirror or no council gives them; the section stage makes a kerbed street that wide (`core.kerbs.measured_widths`).
    road_widths: Callable[[list, Settings], object] | None = None
    # A council's kerb restrictions for a list of bboxes (`providers.councils.kerb_use.KerbUse`), or None: the parking
    # bays, yellow lines and parking signs along its kerbs, and its driveways (`core.parking`). The callable returns
    # None without a mirror, or with one that has none.
    kerb_use: Callable[[list, Settings], object] | None = None
    # A government's speed zones for a list of bboxes (`providers.speed_zones.SpeedZones`), or None: on the
    # roads they cover they set the speed signs and the CAMs' limit (`core.speed_zones`), never the road. The callable
    # returns None without a mirror; `speed_limits_attributions` has each zone `source`'s, credited where
    # one of its zones was used.
    speed_limits: Callable[[list, Settings], object] | None = None
    speed_limits_attributions: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # A road authority's survey of its roads for a list of bboxes (`core.road_survey.Survey`), or None: the safety
    # barriers beside them and how wide their lanes are, never the road's line or tags. The callable returns None without
    # a mirror; `road_survey_attributions` has each `source`'s, credited where something of its was used.
    road_survey: Callable[[list, Settings], object] | None = None
    road_survey_attributions: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # The guard rails and other safety barriers OSM has, in the boxes, as a `core.road_survey.Survey`, or None: read for a
    # route no road authority's survey says anything of the barriers of, never beside one that does.
    road_barriers: Callable[[list, Settings], object] | None = None
    # A road authority's bridge records for a list of bboxes (`providers.tas_list.structures.Records`), or None: the
    # structures and the clearances under them, matched to OSM's bridges by the route stage (`core.bridge_records`) and
    # kept beside OSM's tags. The callable returns None without a mirror (`structures` in the settings).
    structures: Callable[[list, Settings], object] | None = None
    # A vegetation map for the corridor (`core.species.VegetationMap`, `SvtmMap` or `NvisMap`), by centreline and
    # reach; the callable may return None (no mirror configured). A map names the sources it used
    # (`attributions`); the region's is credited for one that doesn't.
    vegetation: Callable[..., object] | None = None
    vegetation_attribution: Attribution | None = None
    # A map that says better than `vegetation` where tree ferns grow (`core.ferns`), by centreline, reach and settings:
    # Victoria's EVCs. None here, or from the callable (no mirror, or outside its state), leaves it to `vegetation`.
    understorey: Callable[..., object] | None = None
    # The ground's classes for the grass (`core.grass.GroundMap`), by centreline, reach and settings, with the DEM's
    # sampler as `elevation` (the mainland's alpine rule); the callable may return None (no mirror configured), and
    # None here leaves the terrain one material with CSP's default grass.
    grass: Callable[..., object] | None = None
    # The vineyards, orchards and crops beside the road (`core.farm_rows.FarmMap`), by centreline, reach and settings;
    # the callable may return None (no mirror configured).
    farms: Callable[..., object] | None = None
    # Where snow lies in winter (`core.snow.Line`), by centreline, or None: where it never lies, whatever the height.
    snow_line: Callable[..., object] | None = None
    # Rivers, lakes and dams as surveyed (`core.water.Mapped`), by centreline, reach and settings, or None: narrow rivers are
    # in no satellite map. Without them water comes from ESA WorldCover alone.
    waterways: Callable[..., list] | None = None
    waterways_attribution: Attribution | None = None
    # Silos, tanks, towers, masts, wind turbines and the like (`core.landmarks.Landmark`s) by bbox in the region's CRS,
    # or None; and each `source`'s credit, for those whose landmarks were used.
    landmarks: Callable[[tuple, Settings], list] | None = None
    landmarks_attributions: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # By `Mapped.source`, for other maps' water.
    waterways_credits: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # What controls each railway level crossing in a box (west, south, east, north, WGS84) by the state's own record:
    # `{"lon", "lat", "control"}` (`core.railways`), or None. Without it a build takes OpenStreetMap's word.
    level_crossings: Callable[[tuple, Settings], list] | None = None
    level_crossings_attribution: Attribution | None = None
    # The state's own gates, cattle grids, fords and floodways near a route (its points in the region's CRS), as
    # `providers.road_points.near` gives them, or None; and each `source`'s credit, for those the route used
    # (`core.gates`).
    road_points: Callable[[object, Settings], list] | None = None
    # A road authority's own signs for a list of bboxes (`core.posted_signs.Posted`), or None: they stand instead of the
    # made-up speed signs. The callable returns None without a mirror. And each `source`'s credit.
    posted_signs: Callable[[list, Settings], object] | None = None
    posted_signs_attributions: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # The sources among them that list the signs with towns' names too: no name is made up where one has any sign.
    posted_signs_with_names: frozenset[str] = frozenset()
    road_points_attributions: dict[str, Attribution] = field(default_factory=dict, hash=False)
    # The heights of the land past the track's own ground (settings, the region's CRS, how many of the model's cells to one:
    # `scenery_stage.HORIZON_CELLS`; 0 as it is), and their credit; None: Geoscience Australia's DEM-S.
    far_heights: Callable[[Settings, int, int], tuple] | None = None
    # The country's own marker posts and speed signs (`core.furniture`), and whether Australia's signs stand.
    rules: RoadRules = AUSTRALIAN_RULES
    country: str = "Australia"
    state: str = ""
    height_datum: str = "AHD"
    # A road longer than this has its mesh and scenery stages built one after the other (`pipeline.runner`), or None: where
    # both hold so much of the ground along it that the two together would take more memory than a build may have.
    in_turn_km: float | None = None

    # Its land, as a `shapely` polygon of longitudes and latitudes, where `bbox` holds some of another country's; else None.
    outline: object | None = field(default=None, hash=False)

    def contains(self, lon: float, lat: float) -> bool:
        w, s, e, n = self.bbox
        return w <= lon <= e and s <= lat <= n and (self.outline is None or self.outline.covers(shapely.Point(lon, lat)))

    @property
    def north(self) -> bool:
        """Whether it's north of the equator, where autumn comes in October."""
        return self.bbox[1] > 0

    @property
    def mirrored(self) -> bool:
        """Whether its roads are built in a mirror, for a country that drives on the right (`core.keep_right`)."""
        return self.rules.right

    def read(self, data: dict) -> dict:
        """Roads as OpenStreetMap has them (`providers.osm.roads`), with the tags the build goes by: its left and right
        in this region's plan, names in letters a sign can have, and what's usual there (`core.usual_roads`)."""
        return usual_roads.on(keep_right.read(latin.names(data), self.epsg), self.rules.usual)

    def to_xy(self) -> Transformer:
        return Transformer.from_crs(LONLAT_CRS, self.epsg, always_xy=True)

    def to_lonlat(self) -> Transformer:
        return Transformer.from_crs(self.epsg, LONLAT_CRS, always_xy=True)


def _tas_dem(settings: Settings):
    """The statewide 2 m DEM; with `tas_lidar_projects` set, under the LiDAR project DEMs in that folder where
    they're more accurate (`providers.tas_list.elevation`; off in production until the 1 m mirror is in place). The
    DEM's release is read from its source (`providers.tas_list.dem.release`)."""
    from mapcreator.providers.tas_list.dem import TasDem

    dem = TasDem(settings.tas_dem_source, settings.cache_dir, user_agent=settings.user_agent)
    if not settings.tas_lidar_projects:
        return dem
    from mapcreator.providers.tas_list.elevation import TasElevation

    return TasElevation(dem, settings.tas_lidar_projects, settings.cache_dir, user_agent=settings.user_agent)


def _tas_canopy(settings: Settings):
    if not settings.tas_chm_source:
        return None
    from mapcreator.providers.tas_list.canopy import TasCanopy

    return TasCanopy(settings.tas_chm_source, settings.cache_dir)


def _tas_footprints(bbox, settings: Settings) -> list:
    """theLIST's footprints with their building types. The stages ask for the same box, so it's read once a build."""
    from mapcreator.providers import corridor_memo
    from mapcreator.providers.tas_list.buildings import records

    key = ("tas_buildings", tuple(bbox), str(settings.cache_dir))
    return corridor_memo.shared(key, lambda: records(bbox, settings), downloads_to=settings.cache_dir)


def _tas_buildings(bbox, settings: Settings):
    return [poly for poly, _ in _tas_footprints(bbox, settings)]


def _tas_building_records(bbox, settings: Settings):
    """theLIST's footprints with their building types; with a local OSM index, each takes the levels, height and roof
    shape of the OSM building over it (`core.buildings.join_osm`), never OSM's outline."""
    from mapcreator.core import buildings as bc

    out = [bc.Building(poly, bc.LIST_KINDS.get(kind, "unknown")) for poly, kind in _tas_footprints(bbox, settings)]
    if settings.osm_index and out:
        from mapcreator.providers.osm import index

        try:
            bc.join_osm(out, index.building_records(settings.osm_index, bbox, TASMANIA_EPSG))
        except Exception as e:  # noqa: BLE001 - OSM's heights are a refinement, never a reason to lose the buildings
            import logging

            logging.getLogger(__name__).warning("OSM building heights unavailable (%s: %s)", type(e).__name__, e)
    return out


TASMANIA_EPSG = 28355


def _tas_power(bbox, settings: Settings):
    from mapcreator.providers.tas_list.power import lines

    return lines(bbox, settings)


def _tas_parcels(bbox, settings: Settings):
    from mapcreator.providers.tas_list.cadastre import lots

    return lots(bbox, settings)


def _tas_parcels_attribution() -> Attribution:
    from mapcreator.providers.tas_list.cadastre import ATTRIBUTION

    return ATTRIBUTION


def _council_kerb_lines(epsg: int) -> Callable[[list, Settings], object]:
    """The councils' kerb lines in the boxes (in `epsg`), from the mirror `kerb_lines` names (or, in development, `live`
    from their servers): Hobart's, Glenorchy's and Launceston's in Tasmania, the Gold Coast's and Waverley's in MGA zone
    56, the City of Perth's in zone 50, two Adelaide councils' in zone 54 (`providers.councils.kerb_lines.AREAS`). None
    where it's not set, or no box is in a council's area."""

    def lines(boxes, settings: Settings):
        from mapcreator.providers.councils import kerb_lines as kl

        boxes = [b for b in boxes if kl.areas_for(b, epsg)]
        if not settings.kerb_lines or not boxes:
            return None
        out = kl.KerbLines()
        for box in boxes:
            got = (kl.live(box, settings.cache_dir, settings.user_agent, epsg) if settings.kerb_lines == "live"
                   else kl.read(settings.kerb_lines, box, epsg))
            out.lines += got.lines
            out.sources |= got.sources
        return out

    return lines


_tas_kerb_lines = _council_kerb_lines(28355)


def _council_road_widths(epsg: int) -> Callable[[list, Settings], object]:
    """The councils' own road widths in the boxes (in `epsg`), each length once, from the kerb lines' mirror (`kerb_lines`;
    or, in development, `live` from their servers): the Sunshine Coast's, Logan's and Rockhampton's in MGA zone 56, and
    Palmerston's in zone 52 (`providers.councils.road_widths.SOURCES`). None where it's not set, no box is in a council's
    area, or the mirror has none."""

    def widths(boxes, settings: Settings):
        from mapcreator.providers.councils import road_widths as rw

        boxes = [b for b in boxes if rw.areas_for(b, epsg)]
        if not settings.kerb_lines or not boxes:
            return None
        out = {}
        for box in boxes:
            got = (rw.live(box, settings.cache_dir, settings.user_agent, epsg) if settings.kerb_lines == "live"
                   else rw.read(settings.kerb_lines, box, epsg))
            if got is None:
                return None
            out |= {(w.source, w.line.wkb): w for w in got}
        return list(out.values())

    return widths


def _council_retaining_walls(epsg: int) -> Callable[[list, Settings], object]:
    """The councils' retaining walls in the boxes (in `epsg`), each once, and their attributions, from the kerb lines'
    mirror (`kerb_lines`; or, in development, `live` from their servers): the Gold Coast's in MGA zone 56 and
    Launceston's in Tasmania (`providers.councils.retaining_walls.AREAS`). None where it's not set, or the mirror has
    no walls."""

    def walls(boxes, settings: Settings):
        if not settings.kerb_lines:
            return None
        from mapcreator.providers.councils import retaining_walls as rw

        out, sources = {}, set()
        for box in boxes:
            if not rw.areas_for(box, epsg):
                continue
            got = (rw.live(box, settings.cache_dir, settings.user_agent, epsg) if settings.kerb_lines == "live"
                   else rw.read(settings.kerb_lines, box, epsg))
            if got is None:
                return None
            out |= {w.line.wkb: w for w in got[0]}
            sources |= got[1]
        return list(out.values()), [rw.ATTRIBUTIONS[s] for s in sorted(sources)]

    return walls


def _council_street_trees(epsg: int) -> Callable[[list, Settings], object]:
    """The councils' street trees in the boxes (in `epsg`), from the kerb lines' mirror (`kerb_lines`; or, in
    development, `live` from the councils' servers): the City of Hobart's in Tasmania; Melbourne's,
    Greater Geelong's, Latrobe City's and Wodonga's in MGA zone 55; three Adelaide councils' in zone 54; the Cities of
    Sydney's and the Gold Coast's in zone 56
    (`providers.councils.street_trees.AREAS`). None where it's not set, or the mirror has no trees; boxes outside every
    council's area read nothing."""

    def trees(boxes, settings: Settings):
        if not settings.kerb_lines:
            return None
        from mapcreator.providers.councils import street_trees as st

        out = None
        for box in boxes:
            sources = st.areas_for(box, epsg)
            if not sources:
                continue
            got = (st.live(box, settings.cache_dir, settings.user_agent, epsg) if settings.kerb_lines == "live"
                   else st.read(settings.kerb_lines, box, sources))
            if got is None:
                return None
            out = got if out is None else out.merged(got)
        return st.StreetTrees() if out is None else out

    return trees


_tas_street_trees = _council_street_trees(28355)


def _au55_street_trees(boxes, settings: Settings):
    """MGA zone 55's: Melbourne's and three more Victorian councils', and the ACT's from its own mirror (`act_assets`)."""
    from mapcreator.providers.councils import street_trees as st

    act = [b for b in boxes if st.ACT_TREES in st.areas_for(b, 28355)]
    if not act:
        return _tas_street_trees(boxes, settings)
    if not settings.act_assets:
        return None
    from mapcreator.providers.act import assets

    out = st.StreetTrees()
    for box in act:
        out = out.merged(assets.street_trees(settings.act_assets, box))
    return out


def _act_kerb_lines(boxes, settings: Settings):
    """The ACT's kerb lines in the boxes, from its mirror (`act_assets`); None without it."""
    if not settings.act_assets:
        return None
    from mapcreator.providers.act import assets
    from mapcreator.providers.councils import kerb_lines as kl

    out = kl.KerbLines()
    for box in boxes:
        got = assets.kerb_lines(settings.act_assets, box)
        out.lines += got.lines
        out.sources |= got.sources
    return out


def _act_street_lights(boxes, settings: Settings):
    """The ACT's street light columns in the boxes, from its mirror (`act_assets`), each once; None without it."""
    if not settings.act_assets:
        return None
    import numpy as np

    from mapcreator.providers.act import assets

    got = [assets.street_lights(settings.act_assets, box) for box in boxes]
    return np.unique(np.concatenate(got), axis=0) if got else None


def _council_street_lights(epsg: int) -> Callable[[list, Settings], object]:
    """A council's street lights in the boxes (in `epsg`), each once, from the kerb lines' mirror (`kerb_lines`; or, in
    development, `live` from its server): Launceston's in Tasmania, the City of Perth's in MGA zone 50, the City of Moreton Bay's in zone 56
    (`providers.councils.street_lights.AREAS`). None where it's not set, the mirror has none, or no box is in its area."""

    def lights(boxes, settings: Settings):
        import numpy as np

        from mapcreator.providers.councils import street_lights as sl

        boxes = [b for b in boxes if sl.source_for(b, epsg)]
        if not settings.kerb_lines or not boxes:
            return None
        got = [sl.live(b, settings.cache_dir, settings.user_agent, epsg) if settings.kerb_lines == "live"
               else sl.read(settings.kerb_lines, b, epsg) for b in boxes]
        if any(g is None for g in got):
            return None
        every = np.concatenate(got)
        return every[np.unique(every[:, :2], axis=0, return_index=True)[1]]

    return lights


def _council_lights_attribution(source: str) -> Attribution:
    from mapcreator.providers.councils.street_lights import ATTRIBUTIONS

    return ATTRIBUTIONS[source]


def _act_lights_attribution() -> Attribution:
    from mapcreator.providers.act.assets import LIGHTS_ATTRIBUTION

    return LIGHTS_ATTRIBUTION


def _tas_footpaths(boxes, settings: Settings):
    """The City of Hobart's footpaths in the boxes, each once, from the kerb lines' mirror (`kerb_lines`; or, in
    development, `live` from ArcGIS Online); None where it's not set, the mirror has none, or no box is in its area."""
    from mapcreator.core.kerbs import Footways
    from mapcreator.providers.councils import footpaths as fp

    boxes = [b for b in boxes if fp.in_area(b)]
    if not settings.kerb_lines or not boxes:
        return None
    got = [fp.live(b, settings.cache_dir, settings.user_agent) if settings.kerb_lines == "live"
           else fp.read(settings.kerb_lines, b) for b in boxes]
    if any(g is None for g in got):
        return None
    areas = {area.wkb: (area, concrete) for g in got for area, concrete in g.areas}
    return Footways(list(areas.values()), set().union(*(g.sources for g in got)))


def _hobart_kerb_use(boxes, settings: Settings):
    """The City of Hobart's Road Kerb Use in the boxes, from the kerb lines' mirror (`kerb_lines`; or, in development,
    `live` from ArcGIS Online); None where it's not set, or the mirror has none. A restriction in two boxes is one."""
    if not settings.kerb_lines:
        return None
    from mapcreator.providers.councils import kerb_use as ku

    out, seen = ku.KerbUse(), set()
    for box in boxes:
        got = (ku.live(box, settings.cache_dir, settings.user_agent) if settings.kerb_lines == "live"
               else ku.read(settings.kerb_lines, box))
        if got is None:
            return None
        for r in got.restrictions:
            if r.id not in seen:
                seen.add(r.id)
                out.restrictions.append(r)
        out.sources |= got.sources
    return out


def _council_kerb_use(*councils: str) -> Callable[[list, Settings], object]:
    """The kerb restrictions of `councils` (modules of `providers.councils`, all in one MGA zone) in the boxes, from the
    kerb lines' mirror (`kerb_lines`; or, in development, `live` from each council's portal); None where it's not set, or
    the mirror has none of a council's whose area a box is in. Boxes outside every area read nothing. A restriction in
    two boxes is one."""

    def kerb_use(boxes, settings: Settings):
        if not settings.kerb_lines:
            return None
        from importlib import import_module

        from mapcreator.providers.councils import kerb_use as ku

        out, seen = ku.KerbUse(), set()
        for council in councils:
            source = import_module(f"mapcreator.providers.councils.{council}")
            for box in boxes:
                if not source.in_area(box):
                    continue
                got = (source.live(box, settings.cache_dir, settings.user_agent) if settings.kerb_lines == "live"
                       else source.read(settings.kerb_lines, box))
                if got is None:
                    return None
                for r in got.restrictions:
                    if (council, r.id) not in seen:
                        seen.add((council, r.id))
                        out.restrictions.append(r)
                out.sources |= got.sources
        return out

    return kerb_use


def _tas_kerb_use(boxes, settings: Settings):
    """Tasmania's councils' kerb restrictions in the boxes: Launceston's bays and yellow lines where one is in its area
    (`providers.councils.launceston_bays`), else Hobart's (`_hobart_kerb_use`), 150 km away. None where there are none
    to be had."""
    from mapcreator.providers.councils import launceston_bays as lb

    if any(lb.in_area(b) for b in boxes):
        return _council_kerb_use("launceston_bays")(boxes, settings)
    return _hobart_kerb_use(boxes, settings)


def _tas_speed_limits(boxes, settings: Settings):
    """The State roads' speed zones in the boxes, from the mirror `speed_limits` names (or, in development, `live`
    from the layer's host); None where it's not set. A zone in two boxes is one."""
    if not settings.speed_limits:
        return None
    from mapcreator.providers.tas_list import speed_limits as sl

    out = sl.SpeedZones()
    for box in boxes:
        got = (sl.live(box, settings.cache_dir, settings.user_agent) if settings.speed_limits == "live"
               else sl.read(settings.speed_limits, box))
        out = out.merged(got)
    return out


# The mainland states with speed zones: each one's outline (`regions.states`) and the setting that names its mirror.
_SPEED_ZONES = {"VICTORIA": "vic_speed_limits", "NSW": "nsw_speed_limits", "ACT": "act_assets",
                "WESTERN_AUSTRALIA": "wa_speed_limits"}
_SPEED_ZONE_MGA = (49, 50, 51, 52, 54, 55, 56)  # the MGA zones those states lie in


def _speed_zone_provider(state: str):
    if state == "VICTORIA":
        from mapcreator.providers.vic import speed_zones
    elif state == "ACT":
        from mapcreator.providers.act import speed_zones
    elif state == "WESTERN_AUSTRALIA":
        from mapcreator.providers.wa import speed_zones
    else:
        from mapcreator.providers.nsw import speed_zones
    return speed_zones


def _mainland_speed_limits(epsg: int) -> Callable[[list, Settings], object]:
    """The states' speed zones in the boxes (in `epsg`), from the mirrors their settings name (`_SPEED_ZONES`; or, in
    development, `live` from their hosts). The outlines are coarse, so a road near a border reads both sides' mirrors.
    Outside those states they're empty; None where the road is in one and neither it nor a neighbour has a mirror."""

    def zones(boxes, settings: Settings):
        from mapcreator.providers.speed_zones import SpeedZones
        from mapcreator.regions.states import COARSE_DEG

        out = SpeedZones()
        if not boxes:
            return out
        centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        mirrored = {state: source for state, setting in _SPEED_ZONES.items()
                    if (source := getattr(settings, setting, "")) and _may_be_in(centres, epsg, state, COARSE_DEG)}
        if not mirrored and any(_may_be_in(centres, epsg, state) for state in _SPEED_ZONES):
            return None
        for state, source in mirrored.items():
            provider = _speed_zone_provider(state)
            for box in boxes:
                got = (provider.live(box, epsg, settings.cache_dir, settings.user_agent) if source == "live"
                       else provider.read(source, box, epsg))
                out = out.merged(SpeedZones([replace(z, source=state) for z in got.zones]))
        return out

    return zones


def _mainland_speed_limits_attributions() -> dict[str, Attribution]:
    return {state: _speed_zone_provider(state).ATTRIBUTION for state in _SPEED_ZONES}


# The road authorities' surveys (`core.road_survey`): each state's outline (`regions.states`), the setting that names its
# mirror and the provider that reads it, which has `read(path, bbox, epsg, source)` and `ATTRIBUTION`.
_ROAD_SURVEYS = {"NSW": ("nsw_road_widths", "nsw.road_widths"),
                 "VICTORIA": ("vic_road_survey", "vic.road_survey"),
                 "WESTERN_AUSTRALIA": ("wa_road_survey", "wa.road_survey"),
                 "ACT": ("act_assets", "act.road_survey")}


def _road_survey_provider(state: str):
    from importlib import import_module

    return import_module(f"mapcreator.providers.{_ROAD_SURVEYS[state][1]}")


def _mainland_road_survey(epsg: int) -> Callable[[list, Settings], object]:
    """The road authorities' surveys in the boxes (in `epsg`), from the mirrors their settings name. None where the
    road is in none of their states, or none of those it's in has a mirror."""

    def survey(boxes, settings: Settings):
        from mapcreator.core.road_survey import Survey
        from mapcreator.regions.states import COARSE_DEG

        if not boxes:
            return None
        centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        out = None
        for state, (setting, _) in _ROAD_SURVEYS.items():
            path = getattr(settings, setting, "")
            if path and _may_be_in(centres, epsg, state, COARSE_DEG):
                out = out or Survey()
                for box in boxes:
                    out = out.merged(_road_survey_provider(state).read(path, box, epsg, state))
        return out

    return survey


def _mainland_road_survey_attributions() -> dict[str, Attribution]:
    return {state: _road_survey_provider(state).ATTRIBUTION for state in _ROAD_SURVEYS}


# The road authorities that record their signs one by one (`core.posted_signs`): each state's outline (`regions.states`),
# the setting that names its mirror and the provider that reads it, which has `read(path, bbox, epsg, source)`,
# `ATTRIBUTION` and `COMPLETE`, whether it has every speed sign in the state, and `COMPLETE_RULES` where it has every
# stop, give way and turn sign too.
_POSTED_SIGNS = {"VICTORIA": ("vic_speed_signs", "vic.speed_signs"),
                 "WESTERN_AUSTRALIA": ("wa_road_signs", "wa.road_signs"),
                 "SOUTH_AUSTRALIA": ("sa_road_signs", "sa.road_signs"),
                 "ACT": ("act_assets", "act.road_signs")}


def _posted_signs_provider(state: str):
    from importlib import import_module

    return import_module(f"mapcreator.providers.{_POSTED_SIGNS[state][1]}")


def _mainland_posted_signs(epsg: int) -> Callable[[list, Settings], object]:
    """The road authorities' signs in the boxes (in `epsg`), from the mirrors their settings name. None where the road is
    in none of their states, or none of those it's in has a mirror."""

    def signs(boxes, settings: Settings):
        import numpy as np

        from mapcreator.core.posted_signs import Posted
        from mapcreator.regions import states

        centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        out = None
        for state, (setting, _) in _POSTED_SIGNS.items():
            path = getattr(settings, setting, "")
            if not path or not centres or not _may_be_in(centres, epsg, state, states.COARSE_DEG):
                continue
            provider = _posted_signs_provider(state)
            out = out or Posted()
            for box in boxes:
                out = out.merged(Posted(provider.read(path, box, epsg, state)))
            if provider.COMPLETE:
                to = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
                area = shapely.transform(getattr(states, state), lambda p: np.column_stack(to.transform(p[:, 0], p[:, 1])))
                out = out.merged(Posted([], area, area if getattr(provider, "COMPLETE_RULES", False) else None))
        return out

    return signs


def _tas_structures(boxes, settings: Settings):
    """State Growth's bridge records in the boxes, from the mirror `structures` names (or, in development, `live` from
    its services); None where it's not set. Their licences are unconfirmed: the setting stays empty on a worker."""
    if not settings.structures:
        return None
    from mapcreator.providers.tas_list import structures as st

    out = st.Records()
    for box in boxes:
        got = (st.live(box, settings.cache_dir, settings.user_agent) if settings.structures == "live"
               else st.read(settings.structures, box))
        out = out.merged(got)
    return out


def _tas_speed_limits_attributions() -> dict[str, Attribution]:
    from mapcreator.providers.tas_list.speed_limits import ATTRIBUTION

    return {"": ATTRIBUTION}


def _tas_vegetation(centre_xy, reach_m: float, settings: Settings):
    """The trees' communities, from the ground classes' query (`reach.GROUND_M`): one TASVEG query a build."""
    from mapcreator.core import reach
    from mapcreator.core.species import VegetationMap
    from mapcreator.providers.tas_list.tasveg import communities

    return VegetationMap(communities(centre_xy, reach_m, settings, query_m=max(reach_m, reach.GROUND_M)))


def _tas_grass(centre_xy, reach_m: float, settings: Settings, elevation=None, race: bool = False, along=None):
    from mapcreator.core import grass, reach
    from mapcreator.core.farm_rows import CEREAL, GREEN, STUBBLE
    from mapcreator.core.grass import (CROP, CROP_GREEN, TOWN_CODES, WATER_CODES, GroundMap, dried, tasveg_areas,
                                       with_crops)
    from mapcreator.providers.silo import dry_country
    from mapcreator.providers.tas_list.tasveg import ATTRIBUTION, communities

    found = list(communities(centre_xy, reach_m, settings, query_m=max(reach_m, reach.GROUND_M)))
    areas = tasveg_areas(found)
    credits = (ATTRIBUTION,)
    try:
        farms = _tas_farms(centre_xy, reach_m, settings)
    except Exception as e:  # noqa: BLE001 - crops refine the pasture; TASVEG still gives the ground
        log.warning("land use unavailable (%s: %s); crops drawn as pasture", type(e).__name__, e)
    else:
        ground = {CEREAL: CROP, STUBBLE: CROP, GREEN: CROP_GREEN}
        cropped = with_crops(areas, [(f.polygon, ground[f.kind]) for f in farms.farms if f.kind in ground])
        if len(cropped) > len(areas):
            areas, credits = cropped, (*credits, *farms.attributions)
    summer, months = _grass_dryness(centre_xy if along is None else along, TASMANIA_EPSG, race)
    if summer != grass.GREEN or any(months or ()):
        credits = (*credits, dry_country.ATTRIBUTION)
    if summer >= grass.STRAW:
        areas = dried(areas, [c.polygon for c in found if c.code in TOWN_CODES])
    out = GroundMap(areas, attributions=credits)
    out.look, out.months = grass.cured(grass.TASMANIA, summer), months
    out.water_areas = [c.polygon for c in found if c.code in WATER_CODES]
    return out


def _tas_farms(centre_xy, reach_m: float, settings: Settings):
    """The paddocks of theLIST's land use map, always asked for out to the ground's reach: one query a build."""
    from mapcreator.core import reach
    from mapcreator.core.farm_rows import FarmMap
    from mapcreator.providers.tas_list import land_use

    return FarmMap(land_use.farms(centre_xy, max(reach_m, reach.GROUND_M), settings), (land_use.ATTRIBUTION,))


def _tas_vegetation_attribution() -> Attribution:
    from mapcreator.providers.tas_list.tasveg import ATTRIBUTION

    return ATTRIBUTION


def _tas_power_attribution() -> Attribution:
    from mapcreator.providers.tas_list.power import ATTRIBUTION

    return ATTRIBUTION


def _tas_attributions() -> tuple[Attribution, ...]:
    from mapcreator.providers.tas_list.dem import ATTRIBUTION as DEM

    return (OSM, DEM)


def _tas_buildings_attribution() -> Attribution:
    from mapcreator.providers.tas_list.buildings import ATTRIBUTION

    return ATTRIBUTION


def _tas_waterways(centre_xy, reach_m: float, settings: Settings):
    from mapcreator.providers.tas_list.waterways import waterways

    return waterways(shapely.LineString(centre_xy).buffer(reach_m).bounds, settings)


def _tas_waterways_attribution() -> Attribution:
    from mapcreator.providers.tas_list.waterways import ATTRIBUTION

    return ATTRIBUTION


def _osm_landmarks(bbox, settings: Settings, epsg: int) -> list:
    """OSM's landmarks (`providers.osm.landmarks`) from the local index; none without one, or from one built before they
    were indexed."""
    if not settings.osm_index:
        return []
    from mapcreator.providers.osm import landmarks as osm_landmarks
    from mapcreator.providers.osm.roads import INDEX_ERRORS

    try:
        return osm_landmarks.query(settings.osm_index, bbox, epsg)
    except INDEX_ERRORS as e:
        log.warning("OSM's silos, towers and turbines unavailable: %s", e)
        return []


def _osm_petrol_stations(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's petrol stations in a box, from the local index: those a car can use, still there. None without an index, or
    from one built before they were indexed."""

    def stations(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import features
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            found = features.query(settings.osm_index, "fuel", bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's petrol stations unavailable: %s", e)
            return []
        return [f.shape for f in found
                if not any(f.tags.get(k, "no") != "no" for k in ("disused", "abandoned", "aeroway", "waterway"))
                and f.tags.get("location") not in ("underground", "indoor")]

    return stations


def _osm_car_parks(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's car parks in a box, from the local index. None without an index, or from one built before they were indexed."""

    def parks(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import car_parks
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return car_parks.car_parks(settings, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's car parks unavailable: %s", e)
            return []

    return parks


def _osm_platforms(epsg: int, rail_rise_m: float | None = None) -> Callable[[tuple, Settings], list]:
    """OSM's railway and tram platforms in a box, from the local index: `rail_rise_m` high beside a railway, or as high as most
    of Australia's. None without an index, or from one built before they were indexed."""

    def platforms(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import platforms as osm_platforms
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return osm_platforms.platforms(settings, bbox, epsg,
                                           **({"rail_rise_m": rail_rise_m} if rail_rise_m is not None else {}))
        except INDEX_ERRORS as e:
            log.warning("OSM's railway platforms unavailable: %s", e)
            return []

    return platforms


def _osm_street_items(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's benches, bins, post boxes and the like in a box, from the local index. None without an index, or from one built
    before they were indexed."""

    def items(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import street_items
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return street_items.street_items(settings, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's benches, bins and post boxes unavailable: %s", e)
            return []

    return items


def _osm_sand(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's beaches and sand in a box, from the local index. None without an index, or from one built before they were
    indexed."""

    def areas(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import sand
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return sand.sand(settings, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's beaches and sand unavailable: %s", e)
            return []

    return areas


def _osm_sports_grounds(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's sports grounds in a box, from the local index. None without an index, or from one built before they were
    indexed."""

    def grounds(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import sports
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return sports.sports_grounds(settings, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's sports grounds unavailable: %s", e)
            return []

    return grounds


def _osm_playgrounds(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's playgrounds in a box, from the local index. None without an index, or from one built before they were
    indexed."""

    def playgrounds(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import playgrounds as osm
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return osm.playgrounds(settings, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's playgrounds unavailable: %s", e)
            return []

    return playgrounds


def _osm_streets(epsg: int, what: str = "ways", **more) -> Callable[[tuple, Settings], list]:
    """OSM's streets, driveways and tracks in a box, from the local index; none without one, so no public server is asked for
    what's only scenery. `what`: which of `providers.osm.streets`' lists; `more` goes to it."""

    def streets(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import streets as osm
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return getattr(osm, what)(settings, bbox, epsg, **more)
        except INDEX_ERRORS as e:
            log.warning("OSM's %s beside the route unavailable: %s", "streets" if what == "ways" else what, e)
            return []

    return streets


def _osm_paths(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's footpaths and bike paths in a box, as `_osm_streets` has its streets."""
    return _osm_streets(epsg, "paths")


def _council_paths(bbox: tuple, epsg: int, settings: Settings):
    """The City of Moreton Bay's footpaths in a box and the area they're whole in (`providers.councils.footpath_lines`), from
    the kerb lines' mirror (`kerb_lines`; or, in development, `live` from its server); None where it's not set, the mirror
    has none or can't be read, or the box isn't near its area."""
    from mapcreator.providers.councils import footpath_lines as fl

    if not settings.kerb_lines or not fl.sources_for(bbox, epsg):
        return None
    try:
        return (fl.live(bbox, settings.cache_dir, settings.user_agent, epsg) if settings.kerb_lines == "live"
                else fl.read(settings.kerb_lines, bbox, epsg))
    except Exception as e:  # noqa: BLE001 - OSM's alone, as without a mirror
        log.warning("council footpaths unavailable (%s: %s); OSM's", type(e).__name__, e)
        return None


def _paths_with_councils(epsg: int) -> Callable[[tuple, Settings], list]:
    """The footpaths and bike paths in a box: a council's own, and OSM's where it has none."""
    osm = _osm_paths(epsg)

    def paths(bbox: tuple, settings: Settings) -> list:
        from mapcreator.providers.councils import footpath_lines as fl

        got = _council_paths(bbox, epsg, settings)
        return osm(bbox, settings) if got is None else fl.with_osm(got[0], osm(bbox, settings))

    return paths


def _whole_paths(epsg: int) -> Callable[[tuple, Settings], object]:
    """Where a council's footpaths are whole, by box."""

    def area(bbox: tuple, settings: Settings):
        got = _council_paths(bbox, epsg, settings)
        return None if got is None else got[1]

    return area


def _paths_attributions() -> dict[str, list[Attribution]]:
    from mapcreator.providers.councils.footpath_lines import ATTRIBUTIONS

    return ATTRIBUTIONS


def _osm_fences(epsg: int, **more) -> Callable[[tuple, Settings], list]:
    """OSM's fences, walls and hedges in a box, from the local index. None without an index, or from one built before they
    were indexed. `more` goes to `providers.osm.barriers.fences`."""

    def fences(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import barriers
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return barriers.fences(settings, bbox, epsg, **more)
        except INDEX_ERRORS as e:
            log.warning("OSM's fences and walls unavailable: %s", e)
            return []

    return fences


def _osm_road_barriers(epsg: int) -> Callable:
    """OSM's guard rails and other safety barriers in the boxes (in `epsg`), from the local index. None without an index,
    or from one built before they were indexed."""

    def barriers(boxes, settings: Settings):
        from mapcreator.core.road_survey import Survey

        out = Survey()
        if not settings.osm_index:
            return out
        from mapcreator.providers.osm import road_barriers
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            for box in boxes:
                out = out.merged(road_barriers.survey(settings, box, epsg))
        except INDEX_ERRORS as e:
            log.warning("OSM's guard rails unavailable: %s", e)
            return Survey()
        return out

    return barriers


def _osm_trees(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's trees and rows of trees in a box, from the local index; none without an index, or from one built before
    layout 8."""

    def mapped_trees(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import trees
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return trees.trees(settings, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's trees unavailable: %s", e)
            return []

    return mapped_trees


def _osm_street_lights(epsg: int) -> Callable[[list, Settings], object]:
    """OSM's street lights in the boxes (in `epsg`), each once (`providers.osm.street_lamps`), from the local index; None
    without one, or from one built before they were indexed."""

    def lights(boxes, settings: Settings):
        if not settings.osm_index:
            return None
        import numpy as np

        from mapcreator.providers.osm import street_lamps
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            got = [street_lamps.query(settings.osm_index, box, epsg) for box in boxes]
        except INDEX_ERRORS as e:
            log.warning("OSM's street lights unavailable: %s", e)
            return None
        every = np.concatenate(got) if got else np.zeros((0, 4))
        return every[np.unique(every[:, :2], axis=0, return_index=True)[1]]

    return lights


def _in_nsw(epsg: int) -> Callable[[tuple], bool]:
    """Whether a point (in `epsg`) is in New South Wales, by the coarse outlines."""

    def inside(xy: tuple) -> bool:
        import shapely
        from pyproj import Transformer

        from mapcreator.providers.base import LONLAT_CRS
        from mapcreator.regions import states

        at = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(*xy)
        return bool(shapely.contains_xy(states.NSW, *at) and not shapely.contains_xy(states.ACT, *at))

    return inside


def _osm_places_ahead(epsg: int) -> Callable[[tuple, tuple, str, Settings], list]:
    """The places ahead on a numbered road (`providers.osm.ahead`) from the local index; none without one, or from one
    built before places were indexed."""

    def places_ahead(start: tuple, heading: tuple, number: str, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import ahead
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return ahead.along(settings.osm_index, start, heading, number, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's towns ahead unavailable: %s", e)
            return []

    return places_ahead


def _osm_places(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's towns, villages and hamlets (`providers.osm.places`) from the local index; none without one, or from one built
    before they were indexed."""

    def places(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import places as osm_places
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return osm_places.query(settings.osm_index, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's town names unavailable: %s", e)
            return []

    return places


def _osm_passing_places(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's passing places in a box (`providers.osm.passing_places`), from the local index; none without one, or from one
    built before they were indexed."""

    def passing_places(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import passing_places as osm_passing
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return osm_passing.query(settings.osm_index, bbox, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's passing places unavailable: %s", e)
            return []

    return passing_places


def _osm_speed_cameras(epsg: int) -> Callable[[object, Settings], list]:
    """OSM's fixed speed cameras (`providers.osm.speed_cameras`) from the local index; none without one, or from one built
    before they were indexed."""

    def speed_cameras(route, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import speed_cameras as osm_cameras
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        try:
            return osm_cameras.speed_cameras(settings.osm_index, route, epsg)
        except INDEX_ERRORS as e:
            log.warning("OSM's speed cameras unavailable: %s", e)
            return []

    return speed_cameras


def _tas_landmarks(bbox, settings: Settings) -> list:
    """theLIST's landmarks, with OSM's sizes on those both have, and those only OSM has."""
    from mapcreator.core import landmarks as lm
    from mapcreator.providers.tas_list.landmarks import landmarks

    try:
        found = landmarks(bbox, settings)
    except Exception as e:  # noqa: BLE001 - one source of two
        log.warning("theLIST's silos, towers and turbines unavailable (%s: %s)", type(e).__name__, e)
        found = []
    return lm.merged(found, _osm_landmarks(bbox, settings, TASMANIA_EPSG))


def _tas_landmarks_attributions() -> dict[str, Attribution]:
    from mapcreator.providers.tas_list import landmarks as tl

    return {tl.SOURCE: tl.ATTRIBUTION, "OpenStreetMap": OSM_LANDMARKS}


def _tas_level_crossings(bbox, settings: Settings):
    from mapcreator.providers.tas_list.level_crossings import records

    return records(bbox, settings)


def _tas_level_crossings_attribution() -> Attribution:
    from mapcreator.providers.tas_list.level_crossings import ATTRIBUTION

    return ATTRIBUTION


def _snow_line(epsg: int) -> Callable:
    """The snow line at the middle of a track (`providers.copernicus.snow_line`)."""

    def line(centre_xy):
        from mapcreator.providers.copernicus import snow_line

        return snow_line.near(*_middle(centre_xy, epsg))

    return line


TASMANIA = Region(
    key="tas",
    name="Tasmania",
    epsg=28355,  # GDA94 / MGA zone 55, matching the 2 m DEM
    bbox=(143.5, -43.9, 148.6, -39.3),
    elevation=_tas_dem,
    attributions=_tas_attributions(),
    canopy=_tas_canopy,
    buildings=_tas_buildings,
    buildings_attribution=_tas_buildings_attribution(),
    building_records=_tas_building_records,
    petrol_stations=_osm_petrol_stations(TASMANIA_EPSG),
    car_parks=_osm_car_parks(TASMANIA_EPSG),
    sports_grounds=_osm_sports_grounds(TASMANIA_EPSG),
    playgrounds=_osm_playgrounds(TASMANIA_EPSG),
    sand=_osm_sand(TASMANIA_EPSG),
    street_items=_osm_street_items(TASMANIA_EPSG),
    platforms=_osm_platforms(TASMANIA_EPSG),
    streets=_osm_streets(TASMANIA_EPSG),
    paths=_osm_paths(TASMANIA_EPSG),
    asphalt_footpaths=True,
    fences=_osm_fences(TASMANIA_EPSG),
    road_barriers=_osm_road_barriers(TASMANIA_EPSG),
    yard_fences=True,
    letterboxes=True,
    power=_tas_power,
    power_attribution=_tas_power_attribution(),
    parcels=_tas_parcels,
    parcels_attribution=_tas_parcels_attribution(),
    waterways=_tas_waterways,
    waterways_attribution=_tas_waterways_attribution(),
    landmarks=_tas_landmarks,
    landmarks_attributions=_tas_landmarks_attributions(),
    level_crossings=_tas_level_crossings,
    level_crossings_attribution=_tas_level_crossings_attribution(),
    kerb_lines=_tas_kerb_lines,
    street_trees=_tas_street_trees,
    kerb_use=_tas_kerb_use,
    footpaths=_tas_footpaths,
    retaining_walls=_council_retaining_walls(28355),  # Launceston's
    street_lights=_council_street_lights(28355),
    street_lights_attribution=_council_lights_attribution("launceston_lights"),
    traced_lights=_osm_street_lights(TASMANIA_EPSG),
    places=_osm_places(TASMANIA_EPSG),
    places_ahead=_osm_places_ahead(TASMANIA_EPSG),
    speed_cameras=_osm_speed_cameras(TASMANIA_EPSG),
    speed_limits=_tas_speed_limits,
    speed_limits_attributions=_tas_speed_limits_attributions(),
    structures=_tas_structures,
    vegetation=_tas_vegetation,
    vegetation_attribution=_tas_vegetation_attribution(),
    grass=_tas_grass,
    farms=_tas_farms,
    snow_line=_snow_line(TASMANIA_EPSG),
    state="Tasmania",
)

# GA's DEM-S coverage (its header: 113 to 154 E, 10 to 44 S). Beyond it there's no national elevation.
AUSTRALIA_BBOX = (113.0, -44.0, 154.0, -10.0)


def _building_outlines() -> tuple:
    """The mainland's measured building outlines (`providers.building_outlines`): Queensland's."""
    from mapcreator.providers.qld.buildings import OUTLINES as QLD

    return (QLD,)


def _mainland_buildings_credits() -> dict[str, Attribution]:
    from mapcreator.providers.overture import buildings as traced

    return {**{s.name: s.attribution for s in _building_outlines()}, traced.SOURCE: traced.ATTRIBUTION}


def _traced_buildings(bbox: tuple, epsg: int, settings: Settings) -> list:
    """Microsoft's outlines in a box, from the file `building_outlines` names. A file that can't be read costs them,
    never the build."""
    import sqlite3

    from mapcreator.providers.overture import buildings as traced

    if not settings.building_outlines:
        return []
    try:
        return traced.read(settings.building_outlines, bbox, epsg)
    except (OSError, ValueError, sqlite3.Error) as e:
        log.warning("building outlines unavailable (%s: %s); OpenStreetMap's buildings only", type(e).__name__, e)
        return []


def _mainland_building_records(epsg: int) -> Callable[[tuple, Settings], list]:
    """The buildings in a box as `core.buildings.Building`s: a state's measured outlines and the local OSM index's
    footprints with their `building=*`, levels, height and roof shape, put together (`core.measured_buildings`), and
    Microsoft's outlines where neither has a building (`_traced_buildings`). Without outlines, OSM's alone; without an
    index, the outlines alone: public Overpass is for light development use, so it isn't asked for buildings at all.
    The stages ask for the same box, so it's put together once a build."""

    def load(bbox: tuple, settings: Settings) -> list:
        from mapcreator.core import measured_buildings
        from mapcreator.providers import building_outlines
        from mapcreator.providers.osm import index

        osm = index.building_records(settings.osm_index, bbox, epsg) if settings.osm_index else []
        there = measured_buildings.combine(building_outlines.measured(bbox, epsg, settings, _building_outlines()), osm)
        return measured_buildings.fill(there, _traced_buildings(bbox, epsg, settings))

    def records(bbox: tuple, settings: Settings) -> list:
        from mapcreator.core import reach
        from mapcreator.providers import corridor_memo

        key = ("buildings", epsg, tuple(bbox), isinstance(bbox, reach.Box), str(settings.osm_index),
               str(settings.building_outlines), str(settings.cache_dir))
        return corridor_memo.shared(key, lambda: load(bbox, settings), downloads_to=settings.cache_dir)

    return records


def _mainland_buildings(epsg: int) -> Callable[[tuple, Settings], list]:
    """`_mainland_building_records`' footprints alone, with the names of the measured sources among them
    (`core.buildings.Footprints`)."""
    records = _mainland_building_records(epsg)

    def buildings(bbox: tuple, settings: Settings) -> list:
        from mapcreator.core.buildings import Footprints

        return Footprints(records(bbox, settings))

    return buildings


def _nvis_corridor(source: str, epsg: int, centre_xy, reach_m: float):
    """NVIS's cells for the corridor (`Nvis.load_corridor(centre_xy, reach_m)`), cut from one read a build: the ground
    classes' (`landcover.REGION_M` round the corridor's box), shared by the stages (`providers.corridor_memo`)."""
    from mapcreator.core import landcover
    from mapcreator.providers import corridor_memo
    from mapcreator.providers.dcceew import nvis

    load_m = max(reach_m, landcover.REGION_M)

    def load():
        reader = nvis.Nvis(source, epsg)
        reader.load_corridor(centre_xy, load_m)
        return reader

    key = ("nvis", source, epsg, corridor_memo.corridor_key(centre_xy), load_m)
    return corridor_memo.shared(key, load).subset(centre_xy, reach_m)


def _svtm_corridor(source: str, epsg: int, centre_xy, reach_m: float, halo_m: float = 0.0):
    """SVTM's blocks for the corridor (`Svtm.load_corridor(centre_xy, reach_m, halo_m)`), cut from one read a build:
    out to the ground classes' reach (`reach.GROUND_M`) with the trees' halo (`species.SVTM_NEAREST_M`), shared by
    the stages (`providers.corridor_memo`)."""
    from mapcreator.core import reach, species
    from mapcreator.providers import corridor_memo
    from mapcreator.providers.nsw import svtm

    load_m, load_halo = max(reach_m, reach.GROUND_M), max(halo_m, species.SVTM_NEAREST_M)

    def load():
        reader = svtm.Svtm(source, epsg)
        reader.load_corridor(centre_xy, load_m, halo_m=load_halo)
        return reader

    key = ("svtm", source, epsg, corridor_memo.corridor_key(centre_xy), load_m, load_halo)
    return corridor_memo.shared(key, load).subset(centre_xy, reach_m, halo_m)


def _qld_re_corridor(source: str, epsg: int, centre_xy, reach_m: float, halo_m: float = 0.0):
    """Queensland's REs for the corridor (`RegionalEcosystems.load_corridor(centre_xy, reach_m, halo_m)`), cut from one
    read a build: out to the ground classes' reach (`reach.GROUND_M`) with the trees' halo (`species.QLD_RE_NEAREST_M`),
    shared by the stages (`providers.corridor_memo`)."""
    from mapcreator.core import reach, species
    from mapcreator.providers import corridor_memo
    from mapcreator.providers.qld import regional_ecosystems as qre

    load_m, load_halo = max(reach_m, reach.GROUND_M), max(halo_m, species.QLD_RE_NEAREST_M)

    def load():
        reader = qre.RegionalEcosystems(source, epsg)
        reader.load_corridor(centre_xy, load_m, halo_m=load_halo)
        return reader

    key = ("qld_re", source, epsg, corridor_memo.corridor_key(centre_xy), load_m, load_halo)
    return corridor_memo.shared(key, load).subset(centre_xy, reach_m, halo_m)


def _middle(centre_xy, epsg: int) -> tuple[float, float]:
    """The longitude and latitude of the middle of a centreline's box."""
    import numpy as np
    from pyproj import Transformer

    from mapcreator.providers.base import LONLAT_CRS

    xy = np.asarray(centre_xy, dtype=float).reshape(-1, 2)
    mid = (xy.min(axis=0) + xy.max(axis=0)) / 2
    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(*mid)
    return float(lon), float(lat)


def _latitude(centre_xy, epsg: int) -> float:
    return _middle(centre_xy, epsg)[1]


def _grass_dryness(centre_xy, epsg: int, race: bool) -> tuple[int, tuple[int, ...] | None]:
    """How dry the grass along the road is in midsummer (`grass.GREEN` to DRY), and in each month (GREEN, FADING or
    STRAW): the middle one of what's found at points spread along it. A race track's is watered: green, or straw all year
    where the climate is dry, so it has no months."""
    import numpy as np

    from mapcreator.core import grass
    from mapcreator.providers.silo import dry_country as dc

    xy = np.asarray(centre_xy, dtype=float).reshape(-1, 2)
    xy = xy[np.linspace(0, len(xy) - 1, 51).astype(int)]
    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(xy[:, 0], xy[:, 1])
    middle = len(xy) // 2
    found = sorted(dc.summer_grass(x, y) for x, y in zip(lon, lat))[middle]
    if race:
        return (found if found == grass.DRY else grass.GREEN), None
    return found, tuple(int(k) for k in np.sort([dc.year_grass(x, y) for x, y in zip(lon, lat)], axis=0)[middle])


def _mainland_vegetation(epsg: int) -> Callable:
    """Tree families from the local mirrors, each handing over to the next where the corridor leaves its state: NSW's
    SVTM in NSW (`svtm_source`), Queensland's REs in Queensland (`qld_re_source`), NVIS's subgroups elsewhere
    (`nvis_source`); none without any. A map whose state the corridor doesn't enter isn't used. If the REs can't be
    read, NVIS types the trees in Queensland, with a warning."""

    def vegetation(centre_xy, reach_m: float, settings: Settings):
        """`typed`'s map, with savanna trees at savanna spacing where the road is in savanna country (`core.savanna`,
        judged on NVIS, as the ground's look is)."""
        from mapcreator.core import landcover, savanna

        vmap = typed(centre_xy, reach_m, settings)
        if vmap is None or not settings.nvis_source or _latitude(centre_xy, epsg) <= savanna.SAVANNA_SOUTH_LAT:
            return vmap
        region = landcover.region_points(centre_xy)
        source = _nvis_corridor(settings.nvis_source, epsg, centre_xy, landcover.REGION_M)
        cover = landcover.savanna_cover(source.subgroups(region[:, 0], region[:, 1]), _latitude(centre_xy, epsg))
        return vmap if cover is None else savanna.SavannaMap(vmap, centre_xy, cover)

    def typed(centre_xy, reach_m: float, settings: Settings):
        from mapcreator.core import species

        vmap = None
        if settings.nvis_source:
            from mapcreator.providers.dcceew import nvis

            source = _nvis_corridor(settings.nvis_source, epsg, centre_xy, reach_m)
            vmap = species.NvisMap(source, attributions=(nvis.ATTRIBUTION,))
        qld_source = getattr(settings, "qld_re_source", "")
        if qld_source:
            import logging

            from mapcreator.providers.qld import regional_ecosystems as qre

            try:
                source = _qld_re_corridor(qld_source, epsg, centre_xy, reach_m, halo_m=species.QLD_RE_NEAREST_M)
            except Exception as e:  # noqa: BLE001 - the REs refine the trees' kinds; NVIS still gives them
                logging.getLogger(__name__).warning("Queensland RE unavailable for the trees (%s: %s); NVIS types them",
                                                    type(e).__name__, e)
            else:
                if any((b != qre.NO_DATA).any() for b in source.blocks.values()):  # some of it is in Queensland
                    vmap = species.QldReMap(source, vmap, attributions=(qre.ATTRIBUTION,))
        if settings.svtm_source:
            from mapcreator.providers.nsw import svtm

            source = _svtm_corridor(settings.svtm_source, epsg, centre_xy, reach_m, halo_m=species.SVTM_NEAREST_M)
            if any((b != svtm.NO_DATA).any() for b in source.blocks.values()):  # some of it is in NSW
                return species.SvtmMap(source, vmap, attributions=(svtm.ATTRIBUTION,))
        return vmap

    return vegetation


def _vic_understorey(epsg: int) -> Callable:
    """Tree ferns by Victoria's EVCs (`evc_source`); None without the mirror, or where the corridor has no EVC."""

    def understorey(centre_xy, reach_m: float, settings: Settings):
        source = getattr(settings, "evc_source", "")
        if not source or not _may_be_in(centre_xy, epsg, "VICTORIA"):
            return None
        from mapcreator.core import ferns
        from mapcreator.providers.vic import evc

        evcs = evc.Evcs(source, epsg)
        evcs.load_corridor(centre_xy, reach_m)
        if not any((b != evc.NO_DATA).any() for b in evcs.blocks.values()):
            return None
        return ferns.EvcFerns(evcs, attributions=(evc.ATTRIBUTION,))

    return understorey


def _mainland_grass(epsg: int) -> Callable:
    """The ground's classes (`core.landcover.RasterGroundMap`) from NVIS's subgroups (`nvis_source`), ABARES' land use
    (`clum_source`), WorldCover and the DEM's heights (`elevation`, a sampler); None without the NVIS mirror, so the
    terrain stays one material. Without CLUM, or if WorldCover can't be read, the classes come from what's left,
    with a warning."""

    def ground(centre_xy, reach_m: float, settings: Settings, elevation=None, race: bool = False, along=None):
        if not settings.nvis_source:
            return None
        import logging

        import numpy as np

        from mapcreator.core import grass as grass_core, landcover, savanna
        from mapcreator.providers.dcceew import nvis
        from mapcreator.providers.silo import dry_country

        log = logging.getLogger(__name__)
        # The corridor, and the region the look is judged on.
        source = _nvis_corridor(settings.nvis_source, epsg, centre_xy, landcover.REGION_M)
        region = landcover.region_points(centre_xy)
        around = source.subgroups(region[:, 0], region[:, 1])
        share = landcover.arid_share(around)
        credits, notes = [nvis.ATTRIBUTION], []
        clum = None
        if settings.clum_source:
            try:
                from mapcreator.providers.abares import clum as clum_mod

                clum = clum_mod.Clum(settings.clum_source, epsg)
                clum.load_corridor(centre_xy, reach_m)
                credits.append(clum_mod.ATTRIBUTION)
            except Exception as e:  # noqa: BLE001 - land use refines the classes; NVIS and WorldCover still work
                log.warning("CLUM land use unavailable (%s: %s); ground classes from NVIS and WorldCover only",
                            type(e).__name__, e)
                clum, notes = None, notes + ["CLUM unavailable"]
        else:
            log.warning("no CLUM mirror configured (clum_source); ground classes from NVIS and WorldCover only")
            notes.append("CLUM not configured")
        states = []  # each (sampler, credit): credited once it has classed a point (`RasterGroundMap.attributions`)
        for state in _STATE_GROUND:
            sampler, credit, note = state(centre_xy, reach_m, settings, epsg)
            if sampler is not None:
                states.append((sampler, credit))
            if note:
                notes.append(note)
        cover = None
        try:
            from mapcreator.providers.esa.worldcover import LAND_COVER, WorldCover

            cover = WorldCover(settings.cache_dir, epsg)
            cover.load_corridor(np.asarray(centre_xy, dtype=float), reach_m)
            credits.append(LAND_COVER)
        except Exception as e:  # noqa: BLE001 - WorldCover refines the classes at 10 m; NVIS still works
            log.warning("WorldCover unavailable for the ground classes (%s: %s)", type(e).__name__, e)
            cover, notes = None, notes + ["WorldCover unavailable"]
        lon, lat = _middle(centre_xy, epsg)
        savanna_cover = landcover.savanna_cover(around, lat)
        temperate = not dry_country.is_dry(lon, lat) and lat <= savanna.SAVANNA_SOUTH_LAT
        arid = landcover.is_arid(share) and not temperate
        summer, months = (_grass_dryness(centre_xy if along is None else along, epsg, race) if savanna_cover is None and not arid
                          else (grass_core.GREEN, None))
        # Where the climate decided the look, or what the arid classes are drawn as.
        if summer != grass_core.GREEN or any(months or ()) or temperate and share > 0:
            credits.append(dry_country.ATTRIBUTION)
        out = landcover.RasterGroundMap(
            source.subgroups, worldcover=cover.classes if cover is not None else None, elevation=elevation,
            clum=clum.codes if clum is not None else None, states=tuple(states), arid_share=share,
            savanna_cover=savanna_cover, summer=summer, temperate=temperate, attributions=tuple(credits),
            notes=tuple(notes))
        out.months = months
        return out

    return ground


def _mainland_farms(epsg: int) -> Callable:
    """The mainland's vineyards and orchards: OSM's, traced paddock by paddock, from the local index
    (`providers.osm.crops`), and ABARES' 50 m land use (`clum_source`) where OSM has none; None without either. Its
    crops are already in the ground classes (`_mainland_grass`)."""

    def farms(centre_xy, reach_m: float, settings: Settings):
        from mapcreator.core.farm_rows import CROPS, FarmMap
        from mapcreator.providers.abares import clum
        from mapcreator.providers.osm import crops
        from mapcreator.providers.osm.roads import INDEX_ERRORS

        traced, credits = [], ()
        if settings.osm_index:
            near = shapely.LineString(centre_xy).buffer(reach_m)
            try:
                traced = crops.farms(settings.osm_index, near.bounds, epsg)
            except INDEX_ERRORS as e:
                log.warning("vineyards and orchards not read from OSM: %s", e)
        if traced:
            credits = (OSM_CROPS,)
        coarse = []
        if settings.clum_source:
            try:
                source = clum.Clum(settings.clum_source, epsg)
                source.load_corridor(centre_xy, reach_m)
                coarse = crops.beside([f for f in source.farms() if f.kind not in CROPS], traced)
            except Exception as e:  # noqa: BLE001 - OSM's stand without it
                log.warning("vineyards and orchards not read from land use: %s: %s", type(e).__name__, e)
        if coarse:
            credits += (clum.ATTRIBUTION,)
        found = [replace(f, credit=a) for fs, a in ((traced, OSM_CROPS), (coarse, clum.ATTRIBUTION)) for f in fs]
        return FarmMap(found, credits) if credits else None

    return farms


def _may_be_in(centre_xy, epsg: int, area: str, margin: float = 0.0) -> bool:
    """Whether the centreline may be in a state (`regions.states`, a coarse outline by name), or within `margin` degrees
    of its outline."""
    import numpy as np
    from pyproj import Transformer

    from mapcreator.providers.base import LONLAT_CRS
    from mapcreator.regions import states

    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(
        *np.asarray(centre_xy, float).reshape(-1, 2).T)
    return states.may_be_in(getattr(states, area), lon, lat, margin)


def _state_ground(name: str, setting: str, load: Callable, area: str) -> Callable:
    """One state map's ground classes over a corridor (`landcover.state_classes`), as (sampler, credit, note):
    the sampler None where the corridor is outside the map or the map has nothing there; without the mirror, or
    if it can't be read, a warning and a note (for grass.json) when the road may be in that state (`area`, an
    outline in `regions.states`), and NVIS classes the ground there."""

    def state(centre_xy, reach_m: float, settings: Settings, epsg: int):
        import logging

        log = logging.getLogger(__name__)
        source = getattr(settings, setting, "")
        if not source:
            if _may_be_in(centre_xy, epsg, area):
                log.warning("no %s mirror configured (%s); ground classes there from NVIS", name, setting)
                return None, None, f"{name} not configured"
            return None, None, ""
        try:
            sampler, credit = load(source, centre_xy, reach_m, epsg)
        except Exception as e:  # noqa: BLE001 - the state map refines the classes; NVIS still gives them
            log.warning("%s unavailable (%s: %s); ground classes there from NVIS", name, type(e).__name__, e)
            return None, None, f"{name} unavailable"
        return sampler, credit, ""

    return state


def _svtm_ground(source: str, centre_xy, reach_m: float, epsg: int):
    """NSW's SVTM: each PCT's class by its formation and vegetation class; None outside NSW."""
    from mapcreator.core import landcover
    from mapcreator.providers.nsw import svtm

    pcts = _svtm_corridor(source, epsg, centre_xy, reach_m)
    if not any((b != svtm.NO_DATA).any() for b in pcts.blocks.values()):
        return None, None  # none of it is in NSW
    classes = {n: landcover.svtm_class(p.formation, p.veg_class) for n, p in pcts.table.items()}
    classes[svtm.NOT_NATIVE] = landcover.CLEARED
    return landcover.state_classes(pcts.pcts, classes, no_data=svtm.NO_DATA), svtm.ATTRIBUTION


def _evc_ground(source: str, centre_xy, reach_m: float, epsg: int):
    """Victoria's EVCs: each EVC's class by its number and group; None where the corridor has none."""
    from mapcreator.core import landcover
    from mapcreator.providers.vic import evc

    evcs = evc.Evcs(source, epsg)
    evcs.load_corridor(centre_xy, reach_m)
    if not any((b != evc.NO_DATA).any() for b in evcs.blocks.values()):
        return None, None  # outside Victoria, or no native vegetation near the road
    classes = {n: landcover.evc_class(e.name, e.group) for n, e in evcs.table.items()}
    return landcover.state_classes(evcs.evcs, classes, no_data=evc.NO_DATA), evc.ATTRIBUTION


def _qld_re_ground(source: str, centre_xy, reach_m: float, epsg: int):
    """Queensland's Regional Ecosystems: each polygon's class by its dominant RE and broad vegetation group; None
    outside Queensland. Non-remnant land, plantations and water have no class, so CLUM and NVIS decide there."""
    from mapcreator.core import landcover
    from mapcreator.providers.qld import regional_ecosystems as qre

    res = _qld_re_corridor(source, epsg, centre_xy, reach_m)
    if not any((b != qre.NO_DATA).any() for b in res.blocks.values()):
        return None, None  # none of it is in Queensland
    classes = {n: landcover.qld_re_class(r.re1, r.bvg, r.description, r.structure, r.wetland)
               for n, r in res.table.items()}
    return landcover.state_classes(res.numbers, classes, no_data=qre.NO_DATA), qre.ATTRIBUTION


# The state maps finer than NVIS for the ground classes (MAINLAND_GRASS phase 2), in the order they're asked.
_STATE_GROUND = (
    _state_ground("SVTM", "svtm_source", _svtm_ground, "NSW"),
    _state_ground("EVC", "evc_source", _evc_ground, "VICTORIA"),
    _state_ground("Queensland RE", "qld_re_source", _qld_re_ground, "QUEENSLAND"),
)


def _nvis_attribution() -> Attribution:
    from mapcreator.providers.dcceew.nvis import ATTRIBUTION

    return ATTRIBUTION


def _osm_power(epsg: int) -> Callable[[tuple, Settings], list]:
    """Overhead power lines from the local OSM index, in the region's CRS; none without an index."""

    def lines(bbox: tuple, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import index

        return index.power_lines(settings.osm_index, bbox, epsg)

    return lines


def _osm_waterways(epsg: int, australian: bool = True) -> Callable[..., list]:
    """Rivers, lakes and dams from the local OSM index (`providers.osm.waterways`), less those ESA WorldCover sees as
    dry; none without an index. Without WorldCover, only those tagged as dry are left out. Then the rivers Geoscience
    Australia's map says run all year (`providers.ga.watercourses`), where OSM has no water area and doesn't say, unless
    the region isn't `australian`."""

    def waterways(centre_xy, reach_m: float, settings: Settings) -> list:
        if not settings.osm_index:
            return []
        from mapcreator.providers.osm import waterways as osm_water

        near = shapely.LineString(centre_xy).buffer(reach_m)
        found = osm_water.query(settings.osm_index, near.bounds, epsg)
        drawn = select(found, near, centre_xy, reach_m, settings)
        return drawn + perennial(found, drawn, near, settings) if australian else drawn

    def perennial(found, drawn, near, settings: Settings) -> list:
        from mapcreator.providers.ga import watercourses as ga
        from mapcreator.providers.osm import waterways as osm_water

        try:
            lines = ga.watercourses(near.bounds, epsg, settings)
        except Exception as e:  # noqa: BLE001 - OSM's water stands without them
            log.warning("no rivers from the national map: %s: %s", type(e).__name__, e)
            return []
        wet = [m.shape for m in drawn if m.width_m is None]
        return ga.beside(lines, osm_water.told(found), shapely.union_all(wet) if wet else None)

    def select(found, near, centre_xy, reach_m: float, settings: Settings) -> list:
        from mapcreator.providers.esa.worldcover import WorldCover
        from mapcreator.providers.osm import waterways as osm_water

        if not found:
            return []
        try:
            cover = WorldCover(settings.cache_dir, epsg)
            cover.load_corridor(centre_xy, reach_m)
            classes = cover.classes
        except Exception as e:  # noqa: BLE001 - it only says which are dry
            log.warning("rivers and lakes not checked for dry ones: %s: %s", type(e).__name__, e)
            classes = None
        return osm_water.select(found, near, classes)

    return waterways


def _mainland_landmarks(epsg: int) -> Callable[[tuple, Settings], list]:
    """OSM's landmarks from the local index, and in Victoria the silos Vicmap has too (`providers.vic.landmarks`)."""

    def landmarks(bbox: tuple, settings: Settings) -> list:
        from mapcreator.core import landmarks as lm
        from mapcreator.providers.vic import landmarks as vic

        found = _osm_landmarks(bbox, settings, epsg)
        corners = [(x, y) for x in (bbox[0], bbox[2]) for y in (bbox[1], bbox[3])]
        if not _may_be_in(corners, epsg, "VICTORIA"):
            return found
        try:
            silos = vic.landmarks(bbox, epsg, settings)
        except Exception as e:  # noqa: BLE001 - one source of two
            log.warning("Vicmap's silos unavailable (%s: %s)", type(e).__name__, e)
            return found
        return lm.merged(found, silos)

    return landmarks


def _mainland_landmarks_attributions() -> dict[str, Attribution]:
    from mapcreator.providers.vic import landmarks as vic

    return {vic.SOURCE: vic.ATTRIBUTION, "OpenStreetMap": OSM_LANDMARKS}


def _mainland_waterways_credits() -> dict[str, Attribution]:
    from mapcreator.providers.ga.watercourses import ATTRIBUTION, SOURCE

    return {SOURCE: ATTRIBUTION}


def _mainland_cadastres() -> tuple:
    """The states' parcels for the footpaths and fences (`providers.parcels`): Victoria's, Queensland's and New South
    Wales'."""
    from mapcreator.providers.nsw.cadastre import CADASTRE as NSW
    from mapcreator.providers.qld.cadastre import CADASTRE as QLD
    from mapcreator.providers.vic.cadastre import CADASTRE as VIC

    return (VIC, QLD, NSW)


def _mainland_parcels(epsg: int) -> Callable[[tuple, Settings], object]:
    """The land parcels beside the road reserve in a box, from the state it's in (`providers.parcels.lots`); None in
    a state without a cadastre, where the footpaths take the standard widths."""

    def parcels(bbox: tuple, settings: Settings):
        from mapcreator.providers import parcels as par

        cadastres = _mainland_cadastres()
        if settings.act_assets:
            from mapcreator.providers.act import assets

            cadastres += (assets.cadastre(),)
        return par.lots(bbox, epsg, settings, cadastres)

    return parcels


def _qld_bridges(epsg: int) -> Callable[[tuple, Settings], list[dict]]:
    """The register of bridges on Queensland's State roads (`providers.qld.state_bridges`), where a box touches
    Queensland; none elsewhere, or where the service fails (logged): those bridges keep the generic look."""

    def register(bbox: tuple, settings: Settings) -> list[dict]:
        from mapcreator.providers.qld import state_bridges
        from mapcreator.regions import states

        x0, y0, x1, y1 = bbox
        lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(
            [x0, x1, x1, x0, (x0 + x1) / 2], [y0, y0, y1, y1, (y0 + y1) / 2])
        if not states.may_be_in(states.QUEENSLAND, lon, lat):
            return []
        try:
            return state_bridges.bridges(bbox, epsg, settings)
        except Exception as e:  # noqa: BLE001 - the generic bridge stands in
            log.warning("%s unavailable (%s: %s); its bridges keep the generic look", state_bridges.SOURCE,
                        type(e).__name__, e)
            return []

    return register


def _qld_bridges_attribution() -> Attribution:
    from mapcreator.providers.qld.state_bridges import ATTRIBUTION

    return ATTRIBUTION


def _wa_bridges(epsg: int) -> Callable[[tuple, Settings], list[dict]]:
    """Western Australia's timber bridges, and those beside them (`providers.wa.bridges`), placed in `epsg`."""

    def register(bbox: tuple, settings: Settings) -> list[dict]:
        from mapcreator.providers.wa import bridges

        to_xy = Transformer.from_crs(LONLAT_CRS, epsg, always_xy=True)
        box = to_xy.transform_bounds(*bbox, direction="INVERSE")
        return [{**b, "xy": to_xy.transform(b["lon"], b["lat"])} for b in bridges.bridges(box)]

    return register


def _wa_bridges_attribution() -> Attribution:
    from mapcreator.providers.wa.bridges import ATTRIBUTION

    return ATTRIBUTION


def _mainland_road_points() -> tuple:
    """The states with their own gates, cattle grids, fords and floodways (`providers.road_points`): New South
    Wales, and Victoria (no floodways)."""
    from mapcreator.providers.nsw.road_points import ROAD_POINTS as NSW
    from mapcreator.providers.vic.road_points import ROAD_POINTS as VICTORIA

    return (NSW, VICTORIA)


def _road_points(epsg: int) -> Callable[[object, Settings], list]:
    def near(route_xy, settings: Settings) -> list:
        from mapcreator.providers import road_points as rp

        return rp.near(route_xy, epsg, settings, _mainland_road_points())

    return near


def mga_zone(lon: float) -> int:
    """UTM/MGA zone number for a longitude (Australia spans zones 49 to 56)."""
    return int(math.floor((lon + 180) / 6)) + 1


def _vic_town_trees(epsg: int) -> Callable:
    """Victoria's mapped town trees (`providers.vic.town_trees`), or None where the road is outside them."""

    def town_trees(centre_xy, reach_m: float, settings: Settings):
        from mapcreator.providers.vic import town_trees as vic

        found = vic.trees(centre_xy, reach_m, epsg, settings)
        return (found, vic.ATTRIBUTION) if found is not None and len(found) else None

    return town_trees


def _nsw_level_crossings(bbox, settings: Settings):
    """New South Wales' crossings (`providers.nsw.level_crossings`); none are in the other states."""
    from mapcreator.providers.nsw.level_crossings import records

    return records(bbox)


def _nsw_level_crossings_attribution() -> Attribution:
    from mapcreator.providers.nsw.level_crossings import ATTRIBUTION

    return ATTRIBUTION


def _wa_level_crossings(bbox, settings: Settings):
    """Western Australia's crossings (`providers.wa.level_crossings`); none are in the other states."""
    from mapcreator.providers.wa.level_crossings import records

    return records(bbox)


def _wa_level_crossings_attribution() -> Attribution:
    from mapcreator.providers.wa.level_crossings import ATTRIBUTION

    return ATTRIBUTION


@lru_cache(maxsize=None)
def australia(zone: int) -> Region:
    epsg = 28300 + zone  # GDA94 / MGA zone N

    def elevation(settings: Settings):
        from mapcreator.providers.ga.dem_5m import NationalElevation

        return NationalElevation(settings.cache_dir, epsg, nsw_lidar=settings.nsw_lidar,
                                 lidar_surveys=settings.lidar_surveys)

    from mapcreator.providers.ga.dem_s import ATTRIBUTION as DEM_S

    return Region(key=f"au{zone}", name="Australia", epsg=epsg, bbox=AUSTRALIA_BBOX, elevation=elevation,
                  attributions=(OSM, DEM_S), buildings=_mainland_buildings(epsg), buildings_attribution=OSM_BUILDINGS,
                  building_records=_mainland_building_records(epsg),
                  petrol_stations=_osm_petrol_stations(epsg),
                  car_parks=_osm_car_parks(epsg),
                  sports_grounds=_osm_sports_grounds(epsg),
                  playgrounds=_osm_playgrounds(epsg),
                  sand=_osm_sand(epsg),
                  street_items=_osm_street_items(epsg),
                  platforms=_osm_platforms(epsg),
                  streets=_osm_streets(epsg),
                  # With the City of Moreton Bay's own (`providers.councils.footpath_lines`), in MGA zone 56.
                  paths=_paths_with_councils(epsg) if zone == 56 else _osm_paths(epsg),
                  paths_attributions=_paths_attributions() if zone == 56 else {},
                  whole_paths=_whole_paths(epsg) if zone == 56 else None,
                  fences=_osm_fences(epsg), road_barriers=_osm_road_barriers(epsg),
                  mapped_trees=_osm_trees(epsg),
                  house_drives=True, yard_fences=True, letterboxes=True,
                  buildings_credits=_mainland_buildings_credits(),
                  power=_osm_power(epsg), power_attribution=OSM_POWER, parcels=_mainland_parcels(epsg),
                  bridge_register=(_qld_bridges(epsg) if zone in (54, 55, 56) else
                                   _wa_bridges(epsg) if zone in (49, 50, 51, 52) else None),
                  bridge_register_attribution=(_qld_bridges_attribution() if zone in (54, 55, 56) else
                                               _wa_bridges_attribution() if zone in (49, 50, 51, 52) else None),
                  waterways=_osm_waterways(epsg), waterways_attribution=OSM_WATER,
                  traced_lights=_osm_street_lights(epsg),
                  places=_osm_places(epsg), places_ahead=_osm_places_ahead(epsg), school_zone_end_signs=_in_nsw(epsg),
                  speed_cameras=_osm_speed_cameras(epsg),
                  landmarks=_mainland_landmarks(epsg), landmarks_attributions=_mainland_landmarks_attributions(),
                  waterways_credits=_mainland_waterways_credits(),
                  level_crossings=(_nsw_level_crossings if zone in (54, 55, 56) else
                                   _wa_level_crossings if zone in (49, 50, 51, 52) else None),
                  level_crossings_attribution=(_nsw_level_crossings_attribution() if zone in (54, 55, 56) else
                                               _wa_level_crossings_attribution() if zone in (49, 50, 51, 52) else None),
                  # The road authorities' own signs (`_POSTED_SIGNS`): Victoria's speed signs, and
                  # Western Australia's and the ACT's regulatory and warning signs.
                  posted_signs=_mainland_posted_signs(epsg),
                  posted_signs_attributions={k: _posted_signs_provider(k).ATTRIBUTION for k in _POSTED_SIGNS},
                  posted_signs_with_names=frozenset(
                      k for k in _POSTED_SIGNS if getattr(_posted_signs_provider(k), "NAMED", ())),
                  road_points=_road_points(epsg) if zone in (54, 55, 56) else None,
                  road_points_attributions={p.source: p.attribution for p in _mainland_road_points()},
                  vegetation=_mainland_vegetation(epsg), vegetation_attribution=_nvis_attribution(),
                  understorey=_vic_understorey(epsg),
                  grass=_mainland_grass(epsg), farms=_mainland_farms(epsg),
                  snow_line=_snow_line(epsg),
                  height_datum="AHD (approximately; SRTM-derived)",
                  # Brisbane City Council's parking lines (`providers.councils.parking_lines`) and the City of
                  # Sydney's accessible parking (`providers.councils.sydney_bays`) and Waverley's parking
                  # (`providers.councils.waverley`), in MGA zone 56, and the City of Melbourne's parking bays
                  # (`providers.councils.melbourne_bays`), in zone 55.
                  kerb_use={56: _council_kerb_use("parking_lines", "sydney_bays", "waverley"),
                            55: _council_kerb_use("melbourne_bays"),
                            50: _council_kerb_use("perth_bays")}.get(zone),
                  # Victoria's, New South Wales' and Western Australia's speed zones (`providers.vic.speed_zones`,
                  # `providers.nsw.speed_zones`, `providers.wa.speed_zones`).
                  speed_limits=_mainland_speed_limits(epsg) if zone in _SPEED_ZONE_MGA else None,
                  speed_limits_attributions=(_mainland_speed_limits_attributions() if zone in _SPEED_ZONE_MGA
                                             else {}),
                  # The road authorities' surveys (`_ROAD_SURVEYS`): Sydney's State roads (`providers.nsw.road_widths`),
                  # Victoria's (`providers.vic.road_survey`), Western Australia's (`providers.wa.road_survey`) and the
                  # ACT's (`providers.act.road_survey`).
                  road_survey=_mainland_road_survey(epsg),
                  road_survey_attributions=_mainland_road_survey_attributions(),
                  # The City of Gold Coast's and Waverley Council's kerb lines (`providers.councils.kerb_lines`), in MGA zone
                  # 56, and the ACT's (`providers.act.assets`), in zone 55; the City of Perth's, in zone 50;
                  # the Cities of Adelaide's and Port Adelaide Enfield's, in zone 54.
                  kerb_lines={50: _council_kerb_lines(28350), 54: _council_kerb_lines(28354), 55: _act_kerb_lines,
                              56: _council_kerb_lines(28356)}.get(zone),
                  # How wide the Sunshine Coast's, Logan's, Rockhampton's and Palmerston's councils say their streets are
                  # (`providers.councils.road_widths`), in MGA zones 56 and 52.
                  road_widths=_council_road_widths(epsg) if zone in (52, 56) else None,
                  # The City of Gold Coast's retaining walls (`providers.councils.retaining_walls`).
                  retaining_walls=_council_retaining_walls(epsg) if zone == 56 else None,
                  # Melbourne's, three more Victorian councils', Sydney's and the Gold Coast's street trees
                  # (`providers.councils.street_trees`), in MGA zones 55 and 56, the ACT's, in zone 55, and the City
                  # of Perth's, in zone 50, and three Adelaide councils', in zone 54.
                  street_trees={50: _council_street_trees(28350), 54: _council_street_trees(28354),
                                55: _au55_street_trees,
                                56: _council_street_trees(28356)}.get(zone),
                  # The ACT's street lights, and the Cities of Perth's and Moreton Bay's.
                  street_lights={50: _council_street_lights(28350), 55: _act_street_lights,
                                 56: _council_street_lights(28356)}.get(zone),
                  street_lights_attribution=_act_lights_attribution() if zone == 55 else
                  _council_lights_attribution({50: "perth_lights", 56: "moreton_bay_lights"}[zone])
                  if zone in (50, 56) else None,
                  # Victoria's town trees, one by one with their heights (`providers.vic.town_trees`).
                  town_trees=_vic_town_trees(epsg) if zone in (54, 55) else None)


# The countries besides Australia, each a module here with its region in capitals, and whether the hosted service offers it.
# A job file can ask for a road there either way. "Hosting it" in docs/new-zealand.md and docs/britain.md has what must be
# in place for a country to be True.
COUNTRIES = {"new_zealand": True, "britain": True, "cyprus": False, "switzerland": False, "austria": False,
             "slovenia": False, "norway": False, "belgium": False, "luxembourg": False, "slovakia": False,
             "germany": False, "france": False, "portugal": False, "denmark": False, "sweden": False, "estonia": False,
             "poland": False, "usa": False, "canada": False, "netherlands": False}


def _abroad(all_of_them: bool = False) -> list[Region]:
    """The countries besides Australia: those the service offers, or all a job file can ask for. One too wide for one plan is
    several regions here, a zone each, with edges that overlap."""
    out = []
    for name, is_open in COUNTRIES.items():
        if is_open or all_of_them:
            found = getattr(import_module(f"mapcreator.regions.{name}"), name.upper())  # they're made from this module
            out += found if isinstance(found, tuple) else [found]
    return out


def _holding(points: list[tuple[float, float]], all_of_them: bool = False) -> Region | None:
    """The first of them (`_abroad`) with all the points in it, in its zone nearest their middle; None where none has."""
    held = [r for r in _abroad(all_of_them) if all(r.contains(*p) for p in points)] if points else []
    middle = sum(lon for lon, _ in points) / max(len(points), 1)
    return min((r for r in held if r.country == held[0].country), key=lambda r: abs((r.bbox[0] + r.bbox[2]) / 2 - middle),
               default=None)


def supported(joined: str = "and", each: str = "") -> str:
    """The countries the service offers, as a sentence has them: "Australia and New Zealand". `each`: words before one."""
    *most, last = [f"{each}{name}" for name in dict.fromkeys(("Australia", *(r.name for r in _abroad())))]
    return f"{', '.join(most)} {joined} {last}" if most else last


class OutOfArea(ValueError):
    pass


def region_for(lon: float, lat: float) -> Region:
    if TASMANIA.contains(lon, lat):
        return TASMANIA
    w, s, e, n = AUSTRALIA_BBOX
    if w <= lon <= e and s <= lat <= n:
        return australia(mga_zone(lon))
    for country in _abroad():
        if country.contains(lon, lat):
            return country
    raise OutOfArea(f"({lon:.4f}, {lat:.4f}) is outside the supported area: {supported()}")


def same_region(points: list[tuple[float, float]]) -> Region:
    """The region for a set of points. All must be in Tasmania, all in one other country, or all on the national fallback;
    there, the MGA zone is the one for the points' mean longitude, so a route can cross a zone boundary."""
    if not points:
        raise OutOfArea("no points given")
    regions = [region_for(lon, lat) for lon, lat in points]
    alone = [r for r in regions if not r.key.startswith("au")]  # Tasmania's and the other countries'
    if alone and all(r is TASMANIA for r in regions):
        return TASMANIA
    if alone:
        if country := _holding(points):
            return country
        raise OutOfArea("all waypoints must be in the same region")
    mean_lon = sum(lon for lon, _ in points) / len(points)
    return australia(mga_zone(mean_lon))


def job_region(waypoints) -> Region:
    """The region a job's pipeline works in, from its waypoints (anything with .lon and .lat). Every country is
    always here: a job file can ask for a road there, and the service, which asks `region_for` first, can refuse one
    (`_abroad`)."""
    points = [(w.lon, w.lat) for w in waypoints]
    return _holding(points, all_of_them=True) or same_region(points)


# What users are told is supported (names and extents for the map page): Tasmania with detailed data, the rest of Australia
# on the national fallback, and the other countries that are open. Last, since theirs are made from this module.
REGIONS = (TASMANIA, australia(55), *_abroad())
