"""Stage 4: build the road, verges, skirts and terrain as a neutral scene.

Where the region has a vegetation map for the ground (TASVEG in Tasmania), the terrain and the skirt are split
into ground classes (`core.grass`): a material each, so Grass FX grows each class's own grass and the ground
takes its colour. The map is read out to the terrain's edge. Without one, the terrain is one material as before.

Side roads' stubs (`core.stubs`) come from the section stage's plan: each its own ribbon, joined to the road by its
flares, with the road's verge and skirt cut across its mouth and the terrain leaving room for it. Each is closed off
the stage, with police cars at some of the major closures (`core.stub_closures`).

Roundabouts the route drives (`core.roundabouts`) come from the section stage's plan too: the rest of each ring, its
throats where it meets the road, its island, and its exits' stubs and closures. The road's verge and skirt come out on
the island's side between the ring's two ends. A ring that fails the checks on the built meshes is left out whole, and
the road through it is built as before; an exit that fails is left out on its own, as a side road's stub is.

The route's own bridges (`core.bridges`) are planned here from the profile's bridge stations: a kerb strip and parapets
on every tagged bridge, and an open deck over the ground, with its abutments and piers, where the gap under it allows.
Untagged fills and bridges' closed stretches get 1:2 batters. An open deck that fails the checks on the built meshes is
built again on the ground (`bridges.faults`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial

import numpy as np
import shapely

from mapcreator import cpus
from mapcreator.config import Settings
from mapcreator.core import bridges as bridges_core
from mapcreator.core import tunnels as tunnels_core
from mapcreator.core import fences as fences_core
from mapcreator.core import gates as gates_core
from mapcreator.core import canopies, car_parks, farm_gates, letterboxes, playgrounds, sports_grounds, street_items
from mapcreator.core import zebra_marks
from mapcreator.core import closures as closures_core
from mapcreator.core import between_roads, circuit, coarse_ground, combined, furniture, grass, junctions, mesh, own_legs, police_car, reach, roadside, signals, stub_closures, stubs
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import bus_stops as bus_core
from mapcreator.core import lane_marks, motorway_signs, motorways
from mapcreator.core import field_edges
from mapcreator.core import mapped_fences as mapped_core
from mapcreator.core import paved as paved_core
from mapcreator.core import streets as streets_core
from mapcreator.core import parking as parking_core
from mapcreator.core import posted_signs
from mapcreator.core import speed_zones as speed_zones_core
from mapcreator.core import pram_ramps as pram_core
from mapcreator.core import hold_lines, signal_lines
from mapcreator.core import sand as sand_core
from mapcreator.core import sign_boards
from mapcreator.core import signs as signs_core
from mapcreator.core import stage_boards
from mapcreator.core import distance_signs, platforms, rail_wires, road_guide, school_zones, speed_humps, town_names, tram_wires
from mapcreator.core import street_lights as lights_core
from mapcreator.core import centreline as cl
from mapcreator.core import crossing_roads, rail_and_paths, rail_ground, railways, retaining_walls, road_survey, shoulders
from mapcreator.core import stone_arches
from mapcreator.core import ramps as ramps_core
from mapcreator.core import road_wear
from mapcreator.core import roundabouts as rb_core
from mapcreator.core import section as sec_core
from mapcreator.core import banks, validate
from mapcreator.core import timber_bridges
from mapcreator.core import centre_lines, keep_right, usual_roads
from mapcreator.core.road_rules import AUSTRALIA, GiveWay
from mapcreator.core import water as water_core
from mapcreator.core.centreline import normals
from mapcreator.core.layout import layouts_for
from mapcreator.core.scene import LocalFrame, Material, Scene
from mapcreator.job import Job, Signals
from mapcreator.pipeline import joins, profile_stage, race_track, route_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import masonry_bridges
from mapcreator.providers.base import (OSM, OSM_BARRIERS, OSM_LINES, OSM_PLACES, OSM_PLATFORMS, OSM_ROAD_BARRIERS, OSM_SAND,
                                       OSM_SPEED_CAMERAS, OSM_STREET_ITEMS, OSM_STREET_LIGHTS)
from mapcreator.regions import FINE_DEM_M, job_region

STAGE = "04_mesh"
IN_STREET_M = 0.4  # a bench or a letterbox this far inside the asphalt beside the route is left out (`_well_inside`)
STREET_MIN_M = 3.2  # estimated: ground narrower than this is a path or a house's driveway (`_off_paved`)
POST_OFF_PAVED_M = 0.3  # a side road's sign stands this far off the ground that's paved beside the route
# Terrain reaches this far either side of the road: the world's edge, 100 m beyond the scenery (`core.reach`).
# Beyond 300 m its lattice is coarse (mesh.OUTER_LATTICE_M). The DEM corridor covers it (profile_stage).
TERRAIN_CORRIDOR_M = reach.TERRAIN_M
TOWN_ASIDE_M = 20.0  # how far each side of the road's middle its ground says whether it's in town (`grass.in_town`)
# The closures on the side roads' stubs, one record each (`core.stub_closures`; the format is in docs/ac-format.md).
CLOSURES = "closures.json"
TRACK_CLOSURES = "track_closures.json"
# The stubs as built: the section stage's plan less any left out here for failing the checks on the built meshes
# (`stubs.faults`), which join its `skipped` (`built_stubs`). The track and validate stages read this one.
STUBS = "stubs.json"
# A stub left out this way means building the road and ground again without it; after this many tries, all are.
STUB_REBUILDS = 3
# The roundabouts as built: the section stage's plan less any ring or exit left out here (`rb_core.settle`).
ROUNDABOUTS = "roundabouts.json"
# The roads crossing the route as built: the section stage's plan, each road's pieces drawn and those left out.
CROSSING_ROADS = "crossing_roads.json"
# The railways and paths crossing the route, each drawn or left out and why (`core.rail_and_paths`).
RAIL_AND_PATHS = "rail_and_paths.json"
# The railway lines and level crossings as drawn (`core.railways`).
RAILWAYS = "railways.json"
# The route's own bridges as built (`core.bridges`; the format is in docs/ac-format.md). The track and validate stages
# read this one.
BRIDGES = "bridges.json"
TUNNELS = "tunnels.json"
# The slip ramps and the shallow forks' gore stubs (`core.forks`) as built: the section stage's plan less any left out
# here (`ramps_core.settle`).
RAMPS = "ramps.json"
# The traffic signal sites and named junctions as drawn (`core.signals`): each site's corner posts (or why one is
# missing), its mast arms, faces and crosswalks, and each named junction's blades and posts.
SIGNALS = "signals.json"
# The kerbs as built (`core.kerbs`): how much, the driveways' crossings and the side roads' returns.
KERBS = "kerbs.json"
# The regulatory signs and zebra crossings as drawn (`core.signs`): each sign's post, or why it isn't drawn, and each
# zebra's stripes.
SIGNS = "signs.json"
SIGN_BOARDS = "sign_boards.json"
# The gates and cattle grids as drawn (`core.gates`), and those left out and why.
GATES = "gates.json"
# The paddock fences as built (`core.fences`): each one's stretch and posts, and how much boundary was left out and why.
FENCES = "fences.json"
# The mapped fences, walls and hedges as built (`core.mapped_fences`): their lines, and how much of each kind there is.
MAPPED_FENCES = "mapped_fences.json"
# The lines of the hedges, walls and fences made up along fields (`core.field_edges`), which trees and bushes keep off.
FIELD_EDGES = "field_edges.json"
# The parking bays, yellow lines and parking signs as drawn (`core.parking`): each post, or why it isn't drawn.
PARKING = "parking.json"
# The lane lines and arrows as painted (`core.lane_marks`): each stretch, or why it isn't painted.
LANES = "lanes.json"
# The stop lines and pedestrian crossing lines at the traffic signals as painted (`core.signal_lines`), by site.
SIGNAL_LINES = "signal_lines.json"
# The give way and stop lines elsewhere, as painted (`core.hold_lines`).
HOLD_LINES = "hold_lines.json"
# The wear drawn on the sealed road (`core.road_wear`): how much of each kind.
ROAD_WEAR = "road_wear.json"
# The bus stops as drawn (`core.bus_stops`): each with its shelter or bench, or why not.
BUS_STOPS = "bus_stops.json"
# The speed humps, raised tables and cushions as built (`core.speed_humps`): each one's shape, or why it isn't built.
SPEED_HUMPS = "speed_humps.json"
STREET_LIGHTS = "street_lights.npz"  # where a street light may stand (`core.street_lights.Plan`), for the track stage
# The speed limits the furniture used (`core.speed_zones`): where a government's speed zones covered the route, and
# where they and OSM's `maxspeed` agree or disagree, with the disagreeing stretches.
SPEED_LIMITS = "speed_limits.json"
# What the on-screen app tells the driver, in metres of stations (`core.road_guide`); none on a race track.
ROAD_GUIDE = "road_guide.json"
# A route on a road OSM classes this high, or with a `ref`, is likely on a State road: going without the State roads'
# speed zones there gets a warning.
STATE_ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link",
                      "secondary_link")

log = logging.getLogger(__name__)


PITCH_CLEAR_M = 10.0  # one of the satellite map's cells


def _not_pitches(is_water, yards, pits=None):
    """The satellite's water less what's on a mapped sports ground: it takes artificial grass for water (a football pitch
    in Lofoten was a pond, Dec 2026). `yards`: `paved.Roofs`, or None. `pits`: a race track's pits and paddock
    (`race_track.pits`), or None, for it takes dark asphalt for water too (Arctic Circle Raceway's paddock)."""
    grounds = [*yards.courts, *yards.ovals] if yards is not None else []
    dry = [g.buffer(PITCH_CLEAR_M) for g in grounds] + ([pits] if pits is not None else [])
    if not dry:
        return is_water
    dry = shapely.union_all(dry)
    shapely.prepare(dry)
    return lambda x, y: is_water(x, y) & ~shapely.contains_xy(dry, x, y)


def _water(c, rb, dem, settings: Settings, region, extra=None, ground=None, yards=None, pits=None
           ) -> tuple[list[water_core.WaterBody], np.ndarray]:
    """Lakes, rivers and sea in the terrain corridor, and the terrain's points along their banks: the region's mapped
    water (`Region.waterways`) where it has some, and ESA WorldCover's permanent water class. Water is scenery: a source
    that can't be read is left out. `extra`: the stubs' ground. `ground`: the heights the mapped water goes by, where
    they aren't the DEM's own. `yards`, `pits`: as `_not_pitches`."""
    corridor, footprint = mesh.terrain_region(rb, TERRAIN_CORRIDOR_M, extra)
    water: list[water_core.WaterBody] = []
    if getattr(region, "waterways", None) is not None:
        try:
            shapes = region.waterways(c["xy"], TERRAIN_CORRIDOR_M, settings)
            water = water_core.mapped(shapes, corridor, footprint, ground or dem.sample, coarse=not cut_batters(dem))
        except Exception as e:  # noqa: BLE001 - scenery, not the road
            log.warning("no mapped rivers: %s: %s", type(e).__name__, e)
    try:
        from mapcreator.providers.esa.worldcover import WATER, WorldCover

        cover = WorldCover(settings.cache_dir, region.epsg)
        cover.load_corridor(c["xy"], TERRAIN_CORRIDOR_M)
        area = corridor.difference(footprint.buffer(0.5))
        seen = _not_pitches(lambda x, y: cover.classes(x, y) == WATER, yards, pits)
        water = water + water_core.bodies(seen, area, dem.sample, known=water)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("no water from WorldCover: unavailable (%s: %s)", type(e).__name__, e)
    return water, water_core.banks(water, corridor, footprint)


def _coarse_at(dem):
    """Which places have heights too coarse to show a shore (`water.sloped`), as a function of points."""
    if getattr(dem, "resolution_m", 2.0) > FINE_DEM_M:
        return None
    return lambda x, y: ~np.asarray(dem.lidar_mask(np.column_stack([x, y])), bool)


def _stays(region, settings: Settings, work: WorkDir, c, dem) -> list | None:
    """What keeps the ground under it where land is brought down to water on coarse heights (`water.sloped`): the houses,
    railways and platforms the scenery stage and this one stand on the DEM's. None on a DEM that's fine throughout."""
    if getattr(dem, "resolution_m", 2.0) <= FINE_DEM_M:
        if not hasattr(dem, "lidar_mask"):
            return None
        try:
            dem.lidar_mask(c["xy"][:1])
        except Exception as e:  # noqa: BLE001 - the shores then stay as the DEM has them
            log.warning("shores left as they are: the LiDAR index is unavailable (%s: %s)", type(e).__name__, e)
            return None
    out = [railways.zone(route_stage.rail_lines(work), 0.0), platforms.zone(getattr(dem, "platforms", ()), 0.0)]
    if region.buildings is not None:
        try:  # the scenery stage's own box, so one read serves both
            out += list(region.buildings(reach.scenery_box(c["xy"]), settings))
        except Exception as e:  # noqa: BLE001 - a shed by the water may then stand off the ground
            log.warning("shores not kept off buildings: footprints unavailable (%s: %s)", type(e).__name__, e)
    return out


def _combined_water(water: list[water_core.WaterBody], region) -> list[combined.Item]:
    """The water drawn, for the track's combined data (`core.combined`)."""
    from mapcreator.providers.esa.worldcover import LAND_COVER as WORLDCOVER

    def credits(w) -> list:
        if not w.mapped:
            return [WORLDCOVER]
        by = [region.waterways_credits.get(s) if s else region.waterways_attribution for s in sorted(w.sources)]
        return [a for a in by if a is not None]

    return [combined.Item(w.polygon, credits(w), {"width": "estimated" if w.estimated else None}) for w in water]


def _ground(region, c, settings: Settings, dem=None, race: bool = False, joined: joins.Joins | None = None):
    """The region's ground classes over the terrain corridor (`core.grass.GroundMap`), or None: without a map
    for the region, or if it can't be read (the ground is then one material, as before). `dem`: its heights, for
    the mainland's alpine rule, and whether it's fine enough for cut batters (`cut_batters`). `race`: whether it's a
    race track, whose grass is watered. `joined`: a network's grass is as dry on each of its roads as on them all."""
    if region.grass is None:
        return None, "none"
    try:
        gmap = region.grass(c["xy"], reach.GROUND_M, settings,
                            elevation=dem.sample if dem is not None else None, **({"race": True} if race else {}),
                            **({"along": np.array(joined.along)} if joined is not None and joined.along else {}))
    except Exception as e:  # noqa: BLE001 - the ground's classes are scenery, not the road
        log.warning("ground classes unavailable (%s: %s); one terrain material", type(e).__name__, e)
        return None, "unavailable"
    if gmap is None:
        return None, "none"  # no mirror configured
    return (gmap, "ok") if len(gmap) else (None, "empty")


LAWN_M = 40.0  # how far back from a street with a nature strip its houses and gardens go


def _city_ground(region, settings: Settings, xy: np.ndarray, paths: dict[str, list] | None = None, lawns=None, sand=()):
    """Which ground is a city centre's, a petrol station's or a car park's, paved, and which a sports ground's, a
    playground's or `sand` (`core.paved.Roofs`), from the region's building footprints and what's mapped; None without any.
    `paths`: `beside_paths`; `lawns`: `_lawns`.
    The ground is only scenery, so footprints that can't be read cost the paving, not the track."""
    if region.buildings is None:
        return None
    stations = petrol_stations(region, settings, xy)
    try:  # the scenery stage's own box, so one read serves both
        bbox = reach.scenery_box(xy)
        footprints = region.buildings(bbox, settings)
        roofs = region.building_records(bbox, settings) if stations and region.building_records is not None else []
    except Exception as e:  # noqa: BLE001 - as above
        log.warning("city centres' ground not paved: footprints unavailable (%s: %s)", type(e).__name__, e)
        return None
    canopies.mark_fuel(roofs, stations)
    parks = mapped_car_parks(region, settings, xy, footprints)
    yards = canopies.forecourts(stations, roofs) + car_parks.grounds(parks, car_parks.CONCRETE)
    sealed = car_parks.grounds(parks, car_parks.SEALED)
    streets = beside_streets(region, settings, xy, footprints, yards + sealed)
    sealed += streets[streets_core.SEALED]
    bare = streets[streets_core.BARE] + car_parks.grounds(parks, car_parks.BARE)
    if paths:
        yards += paths[streets_core.CONCRETE]
        sealed += paths[streets_core.SEALED]
        bare += paths[streets_core.BARE]
    pitches = mapped_sports_grounds(region, settings, xy)
    pitches += sports_grounds.run_offs(pitches, shapely.LineString(xy), yards + sealed + bare)
    yards += sports_grounds.grounds(pitches, sports_grounds.CONCRETE)
    sealed += sports_grounds.grounds(pitches, sports_grounds.SEALED)
    bare += sports_grounds.grounds(pitches, sports_grounds.BARE)
    plays = mapped_playgrounds(region, settings, xy)
    bare += playgrounds.grounds(plays, playgrounds.BARK)
    if not (len(footprints) or yards or bare or sealed or pitches or plays or sand):
        return None
    return paved_core.Roofs(
        footprints, yards, bare, sealed, lawns,
        courts=sports_grounds.grounds(pitches, sports_grounds.COURT) + playgrounds.grounds(plays, playgrounds.RUBBER),
        ovals=sports_grounds.grounds(pitches, sports_grounds.GRASS) + playgrounds.grounds(plays, playgrounds.GRASS),
        sand=[s.shape for s in sand] + playgrounds.grounds(plays, playgrounds.SAND))


def _lawns(c, sec):
    """The ground behind the route's nature strips (kerbed, with no footpath at the kerb), or None without any."""
    kerbs = kerbs_core.Kerbs.from_section(sec)
    if kerbs is None:
        return None
    back = {side: np.where(kerbs.kerbed(side) & (kerbs.paved[side] <= 0), half + LAWN_M, 0.0)
            for side, half in (("L", sec["half_left"]), ("R", sec["half_right"]))}
    if not any(b.any() for b in back.values()):
        return None
    return streets_core.beside_road(c["xy"], c["heading"], back["L"], back["R"])


def beside_streets(region, settings: Settings, xy: np.ndarray, footprints, sealed=()) -> dict[str, list]:
    """The ground under the streets, driveways and tracks beside the route (`core.streets.grounds`); none where they can't
    be read. `sealed`: the other sealed ground there."""
    return streets_core.grounds(mapped_streets(region, settings, shapely.LineString(xy).buffer(streets_core.REACH_M).bounds), xy, footprints, sealed)


def mapped_streets(region, settings: Settings, bbox: tuple) -> list:
    """The streets, driveways and tracks mapped in a box (`core.streets.Street`s); none where they can't be read."""
    if getattr(region, "streets", None) is None:
        return []
    try:
        return region.streets(bbox, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("streets beside the route unavailable (%s: %s)", type(e).__name__, e)
        return []


def mapped_paths(region, settings: Settings, xy: np.ndarray) -> list:
    """The footpaths and bike paths mapped beside the route (`core.streets.Street`s); none where they can't be read."""
    if getattr(region, "paths", None) is None:
        return []
    try:
        return region.paths(shapely.LineString(xy).buffer(streets_core.PATH_REACH_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("paths beside the route unavailable (%s: %s)", type(e).__name__, e)
        return []


def paths_used(region, found: list, xy: np.ndarray, out: Path) -> list:
    """The credits of the councils' footpaths among those `found` beside the route, and the list of them and OSM's
    written, where it has both (`core.combined`)."""
    near = shapely.LineString(xy).buffer(streets_core.PATH_REACH_M)
    shapely.prepare(near)
    used = [p for p in found if near.intersects(p.line)]
    councils = sorted({p.source for p in used if p.source})
    if not councils:
        return []
    combined.write(out, "paths", [
        combined.Item(part, section_stage.path_credits_of(region, p.source),
                      {"width_m": round(p.width_m, 1), "surface": p.ground or streets_core.CONCRETE})
        for p in used for part in shapely.get_parts(p.line.intersection(near)) if part.geom_type == "LineString"],
        region.to_lonlat())
    return [a for source in councils for a in region.paths_attributions[source]]


def beside_paths(region, settings: Settings, c, sec, drives=(), found: list | None = None, sand=()) -> dict[str, list]:
    """The ground under the footpaths and bike paths beside the route (`core.streets.paths`); none where they can't be read,
    and none on the road's own verges and footpaths. And under the made-up ones behind its nature strips (`Plan.walk`),
    and the houses' made-up driveways (`drives`: `core.house_drives`). `found`: the paths, if they're read already.
    `sand`: `mapped_sand`."""
    if found is None:
        found = mapped_paths(region, settings, c["xy"])
    kerbs = kerbs_core.Kerbs.from_section(sec)
    made = {streets_core.CONCRETE: [d.shape for d in drives], streets_core.SEALED: [], streets_core.BARE: []}
    if kerbs is not None and "walk_left" in sec:
        for side, name, sign in (("L", "left", 1), ("R", "right", -1)):
            back, walk = sec[f"half_{name}"] + kerbs_core.CHANNEL_M + kerbs.path[side], sec[f"walk_{name}"]
            for kind, on in ((streets_core.CONCRETE, kerbs.concrete[side]), (streets_core.SEALED, ~kerbs.concrete[side])):
                made[kind] += streets_core.bands(c["xy"], c["heading"], sign * back, sign * (back + walk), on & (walk > 0))
    if not found:
        return made if any(made.values()) else {}
    out = {}
    for side, half in (("L", sec["half_left"]), ("R", sec["half_right"])):
        verge = np.full(len(c["xy"]), mesh.VERGE_M)
        if kerbs is not None:
            behind = np.where(kerbs.paved[side] > 0, streets_core.BEHIND_M, 0.0)
            verge = np.where(kerbs.kerbed(side), kerbs_core.CHANNEL_M + kerbs.path[side] + behind, verge)
        out[side] = half + verge
    drawn = streets_core.paths(found, c["xy"], streets_core.beside_road(c["xy"], c["heading"], out["L"], out["R"]),
                               [s.shape for s in sand])
    return {kind: shapes + made.get(kind, []) for kind, shapes in drawn.items()}


def mapped_car_parks(region, settings: Settings, xy: np.ndarray, footprints) -> list:
    """The car parks beside the route (`core.car_parks.settled`); none where they can't be read."""
    if getattr(region, "car_parks", None) is None:
        return []
    try:
        found = region.car_parks(shapely.LineString(xy).buffer(car_parks.CARS_REACH_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("car parks unavailable (%s: %s)", type(e).__name__, e)
        return []
    return car_parks.settled(found, xy, footprints)


def mapped_sports_grounds(region, settings: Settings, xy: np.ndarray) -> list:
    """The sports grounds beside the route (`core.sports_grounds.settled`); none where they can't be read."""
    if getattr(region, "sports_grounds", None) is None:
        return []
    try:
        found = region.sports_grounds(shapely.LineString(xy).buffer(sports_grounds.REACH_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("sports grounds unavailable (%s: %s)", type(e).__name__, e)
        return []
    return sports_grounds.settled(found, xy)


def mapped_playgrounds(region, settings: Settings, xy: np.ndarray) -> list:
    """The playgrounds beside the route (`core.playgrounds.settled`); none where they can't be read."""
    if getattr(region, "playgrounds", None) is None:
        return []
    try:
        found = region.playgrounds(shapely.LineString(xy).buffer(playgrounds.REACH_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("playgrounds unavailable (%s: %s)", type(e).__name__, e)
        return []
    return playgrounds.settled(found, xy)


def mapped_sand(region, settings: Settings, xy: np.ndarray, look: grass.Look | None = None) -> list:
    """The beaches and sand beside the route (`core.sand.settled`), and in red country (`look`) the beaches alone; none
    where they can't be read."""
    if getattr(region, "sand", None) is None:
        return []
    try:
        found = region.sand(shapely.LineString(xy).buffer(TERRAIN_CORRIDOR_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("beaches and sand unavailable (%s: %s)", type(e).__name__, e)
        return []
    return sand_core.settled([s for s in found if s.beach or look is not grass.ARID], xy)


def _well_inside(streets) -> shapely.Geometry | None:
    """The asphalt and gravel drawn beside the route, less its edges: a bench beside a path stands on its edge, but nothing
    small stands in a side street or a car park."""
    return streets.buffer(-IN_STREET_M) if streets is not None else None


def _off_paved(yards, areas) -> tuple[shapely.Geometry | None, shapely.Geometry | None]:
    """Where no side road's sign stands, near `areas` (boxes): on the asphalt or gravel drawn under the streets beside the
    route, as a slip lane's spreads over what its own mapped width leaves clear. And where one only stands if it must: on
    any ground that's paved there, such as the footpath to a crossing."""
    if yards is None or not areas:
        return None, None
    near = shapely.union_all([shapely.box(*a) for a in areas])
    shapely.prepare(near)
    ground = [g for g in [*yards.streets, *yards.bare] if near.intersects(g)]
    paved = ground + [g for g in yards.forecourts if near.intersects(g)]
    if not paved:
        return None, None
    streets = shapely.union_all(ground).buffer(-STREET_MIN_M / 2).buffer(STREET_MIN_M / 2 + POST_OFF_PAVED_M)
    return None if streets.is_empty else streets, shapely.union_all(paved).buffer(POST_OFF_PAVED_M)


def _street_items(region, settings: Settings, c, sec, kerbs, frame: LocalFrame, meshes: list, blocked: np.ndarray, zones: list
                  ) -> street_items.Built:
    """The benches, bins, post boxes and the like mapped beside the route (`core.street_items`); none where they can't be
    read."""
    if getattr(region, "street_items", None) is None:
        return street_items.Built()
    line = shapely.LineString(c["xy"])
    try:
        found = region.street_items(line.buffer(street_items.REACH_M + float(max(sec["half_left"].max(),
                                                                                  sec["half_right"].max()))).bounds, settings)
        corridor = line.buffer(2 * street_items.REACH_M)
        shapely.prepare(corridor)
        footprints = [p for p in region.buildings(reach.scenery_box(c["xy"]), settings) if corridor.intersects(p)] if (
            found and region.buildings is not None) else []
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("benches, bins and post boxes unavailable (%s: %s)", type(e).__name__, e)
        return street_items.Built()
    placed, planned = street_items.plan(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                        {side: kerbs.kerbed(side) for side in "LR"} if kerbs is not None else None,
                                        footprints, zones, blocked)
    # One on a railway platform stands on the platform.
    built = street_items.build(placed, frame, _TopNear(meshes, frame, (*stub_closures.GROUND_PREFIXES, *PAVED,
                                                                       platforms.PREFIX)))
    built.paints = dict(getattr(region, "rules", AUSTRALIA).street_paints)
    if found:
        built.stats = {**planned, **built.stats}
        log.info("street items: %s", built.stats)
    return built


def petrol_stations(region, settings: Settings, xy: np.ndarray) -> list:
    """The petrol stations round the route, as mapped (`core.canopies`); none where they can't be read."""
    if getattr(region, "petrol_stations", None) is None:
        return []
    try:
        return region.petrol_stations(shapely.LineString(xy).buffer(reach.SCENERY_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("petrol stations unavailable (%s: %s)", type(e).__name__, e)
        return []


def cut_batters(dem) -> bool:
    """Whether the cut batter rule (`classmap.cut_batters`) runs on this DEM: on a fine one (Tasmania's 2 m, GA's 5 m,
    a state DEM), not on DEM-S, whose 30 m cells smooth a cutting away and show natural hillsides as steep instead
    (MAINLAND_GRASS research: Cunninghams Gap's rainforest escarpment). The national fallback says which it chose
    (`NationalElevation.use_fine`)."""
    return bool(getattr(dem, "use_fine", True))


def _ground_shares(meshes, frame: LocalFrame, centre_xy: np.ndarray) -> dict:
    """Each ground material's share of the ground beside the road (verge, skirt and terrain, in plan), out to the
    terrain's edge and within 250 m of the centreline."""
    from scipy.spatial import cKDTree

    ground = [m for m in meshes if m.name.startswith("1GRASS")]
    p = np.vstack([m.positions[m.triangles] for m in ground]).astype(float)
    which = np.repeat(np.arange(len(ground)), [len(m.triangles) for m in ground])
    a, b, cc = p[:, 0], p[:, 1], p[:, 2]
    area = np.abs((b[:, 0] - a[:, 0]) * (cc[:, 2] - a[:, 2]) - (cc[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])) / 2
    en = np.column_stack([p[:, :, 0].mean(axis=1) + frame.e0, -p[:, :, 2].mean(axis=1) + frame.n0])
    near = cKDTree(centre_xy).query(en, distance_upper_bound=250.0, workers=cpus.count())[0] <= 250.0
    out = {}
    for key, weight in (("all", area), ("within_250m", area * near)):
        per_mesh = np.bincount(which, weights=weight, minlength=len(ground))
        whole = float(weight.sum())
        shares: dict[str, float] = {}
        for m, a_m in zip(ground, per_mesh):
            shares[m.material] = shares.get(m.material, 0.0) + float(a_m) / whole
        out[key] = {name: round(v, 4) for name, v in sorted(shares.items(), key=lambda kv: -kv[1])}
    return out


def _cut_area(meshes) -> float:
    """The cut batters' area on the slope (m^2): the terrain's triangles of the cut material."""
    total = 0.0
    for m in meshes:
        if m.material == grass.CUT_MATERIAL and len(m.triangles):
            p = np.asarray(m.positions, dtype=float)[m.triangles]
            total += float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2)
    return round(total, 1)


def built_stubs(work: WorkDir, job: Job) -> list[dict]:
    """The side roads' stubs as the mesh stage built them (`STUBS`): the section stage's plan, less any it left out.
    The section stage's plan where the mesh stage hasn't run, or ran before stubs could be left out."""
    plan = section_stage.stubs(work, job)
    path = work.root / STAGE / STUBS
    if not plan or not path.exists():
        return plan
    return work.read_json(STAGE, STUBS)["stubs"]


def built_pram_ramps(work: WorkDir, job: Job) -> list[dict]:
    """The pram ramps on the route's kerb as the mesh stage drew them (`KERBS`' `ramps`, `core.pram_ramps`): the
    section stage's plan, less any it left out. The section stage's plan where the mesh stage hasn't run."""
    path = work.root / STAGE / KERBS
    if path.exists():
        return work.read_json(STAGE, KERBS).get("ramps", [])
    return (section_stage.pram_ramps(work, job) or {}).get("route", [])


def built_roundabouts(work: WorkDir, job: Job) -> list[dict]:
    """The roundabouts as the mesh stage built them (`ROUNDABOUTS`): the section stage's plan, less any ring or exit it
    left out. The section stage's plan where the mesh stage hasn't run."""
    plan = section_stage.roundabouts(work, job)
    path = work.root / STAGE / ROUNDABOUTS
    if not plan or not path.exists():
        return plan
    return work.read_json(STAGE, ROUNDABOUTS)["roundabouts"]


def masonry(c, runs: list[dict], region) -> dict[int, dict]:
    """Which of the route's own bridges are old masonry arch ones (`stone_arches.styles`): by the published list
    (`providers.masonry_bridges`) or their OSM tags (`runs`, the route stage's runs.json)."""
    rows = bridges_core.rows(c)
    if not rows:
        return {}
    return stone_arches.styles(c, runs, rows, masonry_bridges.near(region.to_xy(), np.asarray(c["xy"], float)))


def timber(c, region, settings: Settings) -> dict[int, dict]:
    """Which of the route's own bridges the region's register says are timber (`timber_bridges.styles`)."""
    rows = bridges_core.rows(c)
    if not rows or region.bridge_register is None:
        return {}
    at = np.concatenate([np.asarray(c["xy"], float)[i0:i1 + 1] for i0, i1 in rows])
    near = 2 * timber_bridges.MATCH_M
    return timber_bridges.styles(c, rows, region.bridge_register((*(at.min(axis=0) - near), *(at.max(axis=0) + near)),
                                                                 settings))


def _combined_bridges(c, of_timber: dict[int, dict], region) -> list[combined.Item]:
    """The route's own bridges, OpenStreetMap's, with what the register says of them, for the track's combined data
    (`core.combined`)."""
    s = np.asarray(c["s"], float)
    return [combined.Item(combined.along(c["xy"], s, s[a], s[b]),
                          [OSM] + [region.bridge_register_attribution] * (a in of_timber),
                          {"from_m": round(float(s[a]), 1), "to_m": round(float(s[b]), 1),
                           **({"material": "timber", "name": of_timber[a]["name"]} if a in of_timber else {})})
            for a, b in bridges_core.rows(c)]


def built_bridges(work: WorkDir) -> list[dict]:
    """The route's own bridges as the mesh stage built them (`BRIDGES`, `core.bridges`): none where it built none, or
    ran before bridges."""
    path = work.root / STAGE / BRIDGES
    return work.read_json(STAGE, BRIDGES)["bridges"] if path.exists() else []


def built_tunnels(work: WorkDir) -> list[dict]:
    """The route's own tunnels as the mesh stage built them (`TUNNELS`, `core.tunnels`), boxes and open cuttings: none
    where it found none, or ran before tunnels."""
    path = work.root / STAGE / TUNNELS
    return work.read_json(STAGE, TUNNELS)["tunnels"] if path.exists() else []


def mouths_as_planned(work: WorkDir, job: Job, c, sec) -> dict[str, np.ndarray] | None:
    """The side roads', roundabouts' and slip ramps' mouths as the section stage planned them, per side: the route's
    own bridges and tunnels keep clear of them (`core.bridges`, `core.tunnels`)."""
    out = _mouths(route_stage.junctions(work, job), section_stage.stubs(work, job),
                  section_stage.roundabouts(work, job), c, sec)
    ramp_plan = section_stage.ramps(work, job)
    if ramp_plan:  # and of the slip ramps' tapers, gores and nose islands (`core.ramps`)
        out = ramps_core.with_masks(out, ramp_plan, c["s"])
    return out


def built_ramps(work: WorkDir, job: Job) -> list[dict]:
    """The slip ramps as the mesh stage built them (`RAMPS`): the section stage's plan, less any it left out. The
    section stage's plan where the mesh stage hasn't run."""
    plan = section_stage.ramps(work, job)
    path = work.root / STAGE / RAMPS
    if not plan or not path.exists():
        return plan
    return work.read_json(STAGE, RAMPS)["ramps"]


class _Kerbed:
    """The kerbs on the route's town stretches as built (`core.kerbs`): the section's, less any where a roundabout or
    a slip ramp took the road's edge (`kerbs.Kerbs.without`), with a vehicular crossing at each driveway's mouth and
    the pram ramps the section stage planned (`core.pram_ramps`)."""

    def __init__(self, kerbs: kerbs_core.Kerbs, s: np.ndarray, x: dict, records: list, p: dict | None = None,
                 pram: dict | None = None):
        self.kerbs, self.s, self.x, self.records = kerbs, np.asarray(s, float), x, records
        self.p = p if p is not None else {k: np.zeros(len(self.s)) for k in "LR"}
        self.pram = pram  # pram_ramps.json, the ramps on the route's kerb as drawn, or None
        self.quads = {k: kerbs.quads(k) for k in "LR"}
        self.stats: dict = {}

    def returns(self) -> dict:
        """Each kerb return's ramp, by (junction, flare), its centre's distance along the flare (`stubs.build`)."""
        if not self.pram:
            return {}
        return {(r["junction"], r["flare"]): float(r["centre_m"]) for r in self.pram.get("returns", [])}

    def meshes(self, rb, s, frame: LocalFrame, cut: dict | None) -> tuple[list, dict]:
        """The road's own kerbs, footpaths and grass behind them, less the quads cut for a side road's mouth."""
        pieces = kerbs_core.Pieces.empty()
        win = kerbs_core.windows(s)
        drawn = {}
        for side in "LR":
            q = self.quads[side] & ~(np.asarray(cut[side], bool) if cut is not None else False)
            k, x, p = self.kerbs.k[side], self.x[side], self.p[side]
            conc = self.kerbs.concrete[side] | (x > 0)
            cols = kerbs_core.ribbon_columns(rb, side, k, x, self.kerbs.paved[side], p)
            kerbs_core.add_strip(pieces, cols, q, np.asarray(s, float), win, conc[:-1] | conc[1:], p)
            drawn[side] = q
        out = kerbs_core.meshes(pieces, frame)
        step = float(s[1] - s[0]) if len(s) > 1 else 1.0
        stats = {"kerb_m": {k: round(float(drawn[k].sum() * step), 1) for k in "LR"},
                 "crossovers": len(self.records), "meshes": len(out),
                 "vertices": int(sum(len(m.positions) for m in out))}
        if self.pram is not None:
            stats["pram_ramps"] = len(self.pram.get("route", []))
        return out, stats


def _kerbed(work: WorkDir, job: Job, found, plan, ramp_plan, rings, c, sec) -> _Kerbed | None:
    """The section's kerbs (`core.kerbs`) as the mesh stage builds them, or None where there are none: none along a
    slip ramp's or a fork's taper, gore and nose (`ramps_core.masks`) or a roundabout's arc (`rb_core.cam_mask`),
    whose own pieces take the road's edge there; and a KC vehicular crossing at each driveway's, service road's,
    track's or private road's mouth on a kerbed stretch, clear of the side roads' mouths."""
    kerbs = kerbs_core.Kerbs.from_section(sec)
    if kerbs is None:
        return None
    s = np.asarray(c["s"], float)
    kerbs = pram_core.built_kerbs(kerbs, s, ramp_plan, rings)
    # The driveways OSM maps, in Hobart the council's own (Q10; `core.parking.driveways`), and those made up for the
    # houses that have none (`core.house_drives`).
    council = parking_core.driveways(section_stage.kerb_use(work)) + section_stage.house_drives(work)
    x, records = pram_core.driveway_crossings(kerbs, found, plan, route_stage.driveways(work, job), s, c["xy"],
                                              c["heading"], sec["half_left"], sec["half_right"], council)
    # The pram ramps on the route's kerb (`core.pram_ramps`), as planned on these same kerbs and crossings; any that
    # meets a crossing after all is left out.
    pram = section_stage.pram_ramps(work, job)
    p = {k: np.zeros(len(s)) for k in "LR"}
    if pram is not None:
        keep = []
        for r in pram.get("route", []):
            span = (s >= r["from_m"] - 1e-6) & (s <= r["to_m"] + 1e-6)
            if (x[r["side"]][span] > 0).any() or (kerbs.k[r["side"]][span] < 0.99).any():
                continue
            keep.append(r)
        pram = {**pram, "route": keep}
        for side in "LR":
            p[side] = kerbs_core.pram_weights(s, [r["row"] for r in keep if r["side"] == side])
    return _Kerbed(kerbs, s, x, records, p, pram)


def _route_edges(c, sec, kerb: _Kerbed | None) -> np.ndarray:
    """The route's verges' (or footpaths') outer edges, off its bridges and tunnels (`core.between_roads`)."""
    paths = kerb.kerbs.ribbon() if kerb is not None else {}
    out, z = {}, {}
    for side, name in (("l", "left"), ("r", "right")):
        half = np.asarray(sec[f"half_{name}"], float)
        width, rise = np.full(len(half), mesh.VERGE_M), np.full(len(half), -mesh.VERGE_M * mesh.VERGE_FALL)
        if f"path_{side}" in paths:
            w, r = (np.asarray(a, float) for a in paths[f"path_{side}"][:2])
            width, rise = np.where(np.isfinite(w), w, width), np.where(np.isfinite(w), r, rise)
        out[side], z[side] = half + width, c["z"] - np.asarray(sec[f"slope_{name}"], float) * half + rise
    keep = np.ones(len(c["s"]), bool)
    for name in ("bridge", "tunnel"):
        if name in c:
            keep &= ~np.asarray(c[name], bool)
    return between_roads.edges(c["xy"], z["l"], z["r"], c["heading"], out["l"], out["r"], keep)


def _road_edges(road: dict) -> np.ndarray:
    """The same of a side road's stub or a slip ramp as planned, where its own verges run."""
    rows, a = road["rows"], int(road["ribbon_from_m"])
    drop = mesh.VERGE_M * mesh.VERGE_FALL
    half = np.asarray(rows["half_m"], float)[a:] + mesh.VERGE_M
    return between_roads.edges(np.asarray(rows["xy"], float)[a:], np.asarray(rows["z_left"], float)[a:] - drop,
                               np.asarray(rows["z_right"], float)[a:] - drop, np.asarray(rows["heading"], float)[a:],
                               half, half)


def _road_and_ground(plan, c, sec, frame, dem, gmap, settings, region, rings=(), crossing=None, crossed=None,
                     decks=None, ramps=(), ramp_out=None, kerb=None, tunnels=None, unpainted=None, verge_climb=None,
                     walls=None, shoulder=None, stays=None, pits=None):
    """The road's ribbon, the stubs (`stubs.build`) and roundabouts (`rb_core.build`), water, and the road, verge, stub,
    ring and terrain meshes for `plan` and `rings`. `crossing`: the roads crossing the route to draw
    (`core.crossing_roads`), kept off the ground the rest takes; what was drawn goes in `crossed["built"]`. `decks`
    (`bridges.Decks`): the route's own bridges. `ramps`: the slip ramps (`ramps_core.build`), built before the
    crossing roads, which keep off them too; what was built goes in `ramp_out["built"]`. `kerb`: the kerbs on town
    stretches (`_Kerbed`), or None. `tunnels` (`tunnels.Tunnels`): the route's own tunnels' boxes, or None.
    `unpainted`: per side, the stations with no edge line (`race_track.edge_gaps`, `section.unmarked_street`), or None.
    `verge_climb`: how steeply a verge may climb to a bank beside the road (`mesh.build_ribbon`), or None.
    `walls` (`retaining_walls.Walls`): the walls the ground stands up behind, or None; what was drawn goes in its
    `records`. `shoulder`: the sealed shoulders' widths per side (`shoulders.widths`), or None. `stays`: what keeps the
    ground under it beside water on coarse heights (`_stays`), or None where there are none. `pits`: a race track's pits
    (`race_track.pits`), or None."""
    ring_pts = rb_core.centres(rings) if rings else None
    # The road's skirt is held short of the roads crossing it as well (`core.crossing_roads`), as of a stub's, and of
    # the slip ramps (`core.ramps`).
    cross_pts = crossing_roads.centres(crossing)
    beside = ramps_core.with_centres(None, ramps)  # every other road's centreline, for the banks beside side roads
    for pts in (ring_pts, cross_pts):
        beside = pts if beside is None else beside if pts is None else np.vstack([beside, pts])
    if rings:
        caps = stubs.mainline_caps(plan, c["xy"], c["heading"], extra=ramps_core.with_centres(
            ring_pts if cross_pts is None else np.vstack([ring_pts, cross_pts]), ramps))
    elif cross_pts is not None or ramps:
        caps = stubs.mainline_caps(plan, c["xy"], c["heading"], extra=ramps_core.with_centres(cross_pts, ramps))
    else:
        caps = stubs.mainline_caps(plan, c["xy"], c["heading"]) if plan else (None, None)
    # Bridges and tunnels: the kerb strip in place of the verge; 1:2 batters on fills for the skirt, and the ground
    # raised over a tunnel's box (`core.tunnels`).
    sample = tunnels.covered(dem.sample) if tunnels else dem.sample
    verges = tunnels_core.merged_verges(decks.verges() if decks else {}, tunnels.verges() if tunnels else {})
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], decks.embanked(sample) if decks else sample,
                           skirt_cap_l=caps[0], skirt_cap_r=caps[1], closed=circuit.is_closed(c["xy"]), run_out=True,
                           verge_climb=verge_climb,
                           **({"leg_l": sec["leg_left"], "leg_r": sec["leg_right"]} if "leg_left" in sec else {}),
                           **verges,
                           **(kerb.kerbs.ribbon() if kerb is not None else {}))
    if walls is not None:
        walls.fit(rb, c["xy"], c["heading"], sample)
    main_xy = np.vstack([c["xy"], ring_pts]) if rings else c["xy"]
    main_xy = ramps_core.with_centres(main_xy, ramps)
    built = (stubs.build(plan, rb, c["s"], frame, dem.sample, skirt=gmap is None, main_xy=main_xy,
                         kerbs=kerb.kerbs if kerb is not None else None,
                         pram=kerb.returns() if kerb is not None else None,
                         corners=np.zeros((0, 2)) if beside is None else beside)
             if plan else None)
    extra = built.footprint if built is not None else None
    ring_built = None
    if rings:
        stub_pts = [stubs._centre(st) for st in plan]
        ring_built = rb_core.build(rings, rb, c["s"], frame, dem.sample, skirt=gmap is None,
                                   others=np.vstack([c["xy"]] + stub_pts),
                                   kerbs=kerb.kerbs if kerb is not None else None)
        cut = {k: ring_built.cut[k] | (built.cut[k] if built is not None else False) for k in "LR"}
        edge_break = {k: ring_built.edge_break[k] | (built.edge_break[k] if built is not None else False)
                      for k in "LR"}
        extra = rb_core.footprint(built, ring_built, cut)
    if decks:  # open decks leave the terrain's footprint (so a road under one runs on under it), and their
        # abutments' faces join it
        extra = decks.footprint(rb, extra)
    ramp_built = None
    if ramps:
        stub_pts = [stubs._centre(st) for st in plan] + ([ring_pts] if rings else [])
        ramp_built = ramps_core.build(ramps, rb, c["s"], frame, dem.sample, skirt=gmap is None,
                                      others=np.vstack([c["xy"]] + stub_pts))
        extra = ramps_core.footprint(extra, ramp_built, len(c["s"]))
    if ramp_out is not None:
        ramp_out["built"] = ramp_built
    cross_built = None
    if crossing and crossing["roads"]:
        # Roads crossing the route (`core.crossing_roads`): each its own ribbon, clear of the ground taken already.
        taken = mesh.terrain_region(rb, TERRAIN_CORRIDOR_M, extra)[1]
        others = np.vstack([main_xy] + [stubs._centre(st) for st in plan])
        # A road under an open deck stands its skirt on the ground kept clear under the deck (`bridges.Decks.capped`),
        # and its verges and skirts are held down there right out to the quads that reach in from beside it (`hold`).
        cross_ground = decks.capped(dem.sample) if decks else dem.sample
        cross_built = crossing_roads.build(crossing, taken, frame, cross_ground, skirt=gmap is None, others_xy=others,
                                           hold=decks.hold if decks else None)
        extra = crossing_roads.footprint(extra, cross_built, len(c["s"]))
        if crossed is not None:
            crossed["built"] = cross_built
    # On coarse ground an open deck's gap is carved: a river under it runs at the carved ground's level, not over it, and
    # the deck's own points hold the ground there.
    carved = bool(decks) and not cut_batters(dem)
    water, bank_points = _water(c, rb, dem, settings, region, extra, decks.ground(dem.sample) if carved else None,
                                getattr(gmap, "yards", None), pits)
    if decks:  # on fine ground only beside a deck being tried again (`bridges.Decks.tighten`)
        bank_points = decks.clear_of(bank_points, only_tight=not carved)
    water_clear = mesh.terrain_region(rb, TERRAIN_CORRIDOR_M, extra)[1] if water else None  # the roads' own ground
    rail_edges = getattr(dem, "rail_edges", None)
    if rail_edges is not None:  # the ground is level under the railways (`core.rail_ground`)
        bank_points = np.vstack([bank_points, rail_edges(*mesh.terrain_region(rb, TERRAIN_CORRIDOR_M, extra), bank_points)])
    if gmap is not None and any(w.mapped for w in water):
        gmap.water = shapely.union_all([w.polygon for w in water])
    # Inside water the terrain sits just under the surface, so the land never shows through it. On coarse heights the land
    # beside it comes down to it as well.
    shores = water_core.sloped(dem.sample, water, *mesh.terrain_region(rb, TERRAIN_CORRIDOR_M, extra), stays,
                               _coarse_at(dem)) if water and stays is not None else dem.sample
    ground = water_core.lowered(shores, water) if water else dem.sample
    if tunnels:  # over a tunnel's box, at least its crest (`core.tunnels`)
        ground = tunnels.covered(ground)
    if decks:  # batters on fills, the ground kept under open decks, and points under them for the terrain
        ground = decks.ground(ground)
        extra = decks.footprint_points(extra, ground)
    ground = rb.run_out(ground)  # the banks behind footpaths, past the skirt
    if crossed is not None:
        crossed["footprint"] = extra  # for the railways and paths under the route's bridges (`_rail_and_paths`)
    # A section stage from before surfaces has no styles: all sealed and marked, as it was built then.
    style = sec["style"] if "style" in sec else np.zeros(len(c["s"]), dtype=np.int8)
    deck_kw = {"kerb": decks.kerb()} if decks else {}
    if tunnels:  # a tunnel's kerb strips, as a bridge's
        deck_kw = {"kerb": {k: tunnels.kerb()[k] | (deck_kw["kerb"][k] if deck_kw else False) for k in "LR"}}
    # With ground classes the skirt goes with the terrain beside it, so only the 2 m verge is mown grass.
    if ring_built is None:
        cut, edge_break = (built.cut, built.edge_break) if built is not None else (None, None)
    cut, edge_break = ramps_core.road_cut(cut, edge_break, ramp_built)
    kerb_meshes = []
    if kerb is not None:
        # Kerbs and footpaths (`core.kerbs`) in place of the verge, less the side roads' mouths, where the returns take
        # over; and no painted edge line where a kerb runs (a town street's channel is its edge).
        deck_kw = {"kerb": {k: kerb.quads[k] | (deck_kw["kerb"][k] if deck_kw else False) for k in "LR"}}
        kerb_meshes, kerb.stats = kerb.meshes(rb, c["s"], frame, cut)
        on = {k: kerb.kerbs.k[k] > 0 for k in "LR"}
        edge_break = on if edge_break is None else {k: np.asarray(edge_break[k], bool) | on[k] for k in "LR"}
    # No centre line where the lanes are painted one by one (`core.lane_marks`), nor on a street with no lines at all.
    # Nor where a country has centre lines of its own (`core.centre_lines`).
    no_centre = [sec[k] for k in ("lane_marked", "bare") if k in sec]
    no_centre += [sec["own_lines"] > 0] if "own_lines" in sec else []
    if no_centre:
        deck_kw = deck_kw | {"lanes": np.logical_or.reduce(no_centre)}
    if tunnels:  # the road under a box's roof in chunks of its own, which CSP lights as inside (`core.tunnels`)
        deck_kw = deck_kw | {"shade": tunnels.shade()}
    if "paving" in sec:  # setts, blocks and bricks (`core.cobbles`)
        deck_kw = deck_kw | {"paving": sec["paving"]}
    shoulder_meshes = []
    if shoulder is not None:  # sealed shoulders in the verge, but where a kerb, a bridge or a side road's mouth is
        away = decks.cut(cut) if decks else cut
        taken = {k: (np.asarray(deck_kw["kerb"][k], bool) if "kerb" in deck_kw else np.zeros(len(c["s"]) - 1, bool))
                 | (np.asarray(away[k], bool)[:len(c["s"]) - 1] if away is not None else False) for k in "LR"}
        drawn, on = shoulders.seal(rb, c["s"], shoulder, style, taken)
        shoulder_meshes = shoulders.meshes(rb, c["s"], frame, style, drawn, on)
        deck_kw = deck_kw | {"kerb": {k: taken[k] | on[k] for k in "LR"}}
    if decks:
        meshes = mesh.ribbon_meshes(rb, c["s"], frame, style=style, skirt=gmap is None, cut=decks.cut(cut),
                                    edge_break=edge_break, unpainted=unpainted, **deck_kw)
    else:
        meshes = mesh.ribbon_meshes(rb, c["s"], frame, style=style, skirt=gmap is None, cut=cut,
                                    edge_break=edge_break, unpainted=unpainted, **deck_kw)
    meshes += kerb_meshes + shoulder_meshes
    meshes += (built.meshes if built is not None else []) + (ring_built.meshes if ring_built is not None else [])
    if cross_built is not None:
        meshes += cross_built.meshes
    meshes += ramp_built.meshes if ramp_built is not None else []
    mesh.share_road_normals(meshes)  # no line of another tone where two road meshes meet
    yards = getattr(gmap, "yards", None)
    if gmap is None:
        meshes += mesh.terrain_meshes(rb, TERRAIN_CORRIDOR_M, ground, frame, extra=extra, points=bank_points)
    else:
        meshes += mesh.terrain_meshes(rb, TERRAIN_CORRIDOR_M, ground, frame, ground=gmap.materials,
                                      classes=grass.MESHES, fold_skirt=True, extra=extra, points=bank_points,
                                      certain=yards.on_yard if yards is not None else None,
                                      edges=yards.edges if yards is not None else (),
                                      cut=grass.CUT_MATERIAL if getattr(gmap, "cuts", True) else None,
                                      laid=grass.LAID, under=partial(gmap.materials, laid=False),
                                      draped=grass.DRAPED)
    mesh.dress_steps(meshes)
    meshes += mesh.ground_hems(meshes, grass.CUT_MATERIAL)
    mesh.share_ground_normals(meshes)  # nor where the strip behind a footpath meets a bank
    meshes += water_core.meshes(water, frame, footprint=water_clear)
    if decks:
        deck_meshes, decks.stats = decks.meshes(rb, frame, ground, cut=cut)
        meshes += deck_meshes
    if walls is not None:
        wall_meshes, walls.records = walls.meshes(frame, cut)
        meshes += wall_meshes
    if tunnels:
        box_meshes, _ = tunnels.meshes(rb, frame)
        meshes += box_meshes
    if rings:
        return rb, (built, ring_built), water, meshes
    return rb, built, water, meshes


def _rail_and_paths(work: WorkDir, c, sec, frame: LocalFrame, dem, meshes, rb, built, cross_built=None,
                    extra=None, ramps=(), lines: bool = True, solid_ok=None
                    ) -> tuple[rail_and_paths.Built, shapely.Geometry | None]:
    """Footbridges and rail bridges over the route, and paths and railways under its own bridges
    (`core.rail_and_paths`), on the ground and road just built, off the route's ribbon, its stubs', the crossing
    roads' (`cross_built`) and the slip ramps' (`ramps`); and `RAIL_AND_PATHS`, what was drawn or left out. `extra`:
    the terrain's footprint as built (`mesh.Footprint`), with the route's open decks out of it (`core.bridges`), so a
    path or railway under one runs on under it; without it, the stubs' alone. `lines`: whether the railways' own
    lines are drawn here too, for a build without `RAILWAYS`. `solid_ok`: as `rail_and_paths.build`'s. Returns that
    footprint too, which the lines keep out of."""
    (work.stage(STAGE) / RAIL_AND_PATHS).unlink(missing_ok=True)
    if extra is None:
        extra = built.footprint if built is not None else None
    footprint = mesh.terrain_region(rb, 1.0, extra)[1]
    if cross_built is not None and cross_built.pieces:
        footprint = shapely.unary_union([footprint] + [shapely.Polygon(pc["outline"]).buffer(0)
                                                       for pc in cross_built.pieces if len(pc["outline"]) >= 3])
    if ramps:
        footprint = shapely.union(footprint, ramps_core.ground(ramps))
    found = route_stage.crossing_lines(work)
    if not found:
        return rail_and_paths.Built(), footprint
    areas = []
    for cr in found:
        st = cr.get("structure") or {}
        pts = np.vstack([np.asarray(p, float).reshape(-1, 2) for p in
                         [cr["line"], st.get("deck") or [], *(st.get("approaches") or [])] if len(p)])
        lo, hi = pts.min(axis=0) - 10.0, pts.max(axis=0) + 10.0
        areas.append((float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
    ground = stub_closures.TopSurface([m for m in meshes if m.name.startswith("1GRASS")], frame, areas)
    road = stub_closures.TopSurface([m for m in meshes if m.name.startswith(mesh.ROAD_PREFIXES)], frame, areas)
    out = rail_and_paths.build(found, c, sec, frame, dem.sample, ground, road, footprint, lines=lines,
                               solid_ok=solid_ok)
    work.write_json(STAGE, RAIL_AND_PATHS, {"version": rail_and_paths.FORMAT_VERSION, "structures": out.records})
    return out, footprint


def _level_crossings(work: WorkDir, c, sec, frame: LocalFrame, runs: list[dict], meshes: list, limits,
                     blocked: dict[str, np.ndarray] | None, kerb: _Kerbed | None,
                     clear: dict[str, np.ndarray] | None = None, look: str = ""):
    """The route's level crossings as planned (`core.railways.plan`), and what draws them once the road is done: the
    plan comes first, as nothing else stands beside the road there. `clear`: the sealed shoulders' (`shoulders.posts`)."""
    road = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                         sec["slope_left"], sec["slope_right"], kerb.kerbs if kerb is not None else None, clear)
    oneway = np.array([kerbs_core._oneway(r["tags"]) for r in runs], bool)[np.asarray(c["run"], int)]
    planned = railways.plan(route_stage.rail_lines(work), road, np.asarray(limits, float), oneway.astype(int),
                            station_of=lambda x: junctions._station(c["xy"], c["s"], np.asarray(x["xy"], float),
                                                                    float(x["at_m"])), blocked=blocked)

    def draw() -> railways.Built:
        reach_m = railways.SEARCH_M + railways.MAX_SHIFT_M + 20.0
        areas = [(x["xy"][0] - reach_m, x["xy"][1] - reach_m, x["xy"][0] + reach_m, x["xy"][1] + reach_m)
                 for x in planned.crossings]
        top = stub_closures.TopSurface([m for m in meshes if m.name.startswith(mesh.ROAD_PREFIXES)], frame, areas)
        sealed = ~np.asarray(sec["unsealed"], bool) if "unsealed" in sec else np.ones(len(c["s"]), bool)
        return railways.furnish(planned, road, frame, top, sealed=sealed, oneway=oneway, look=look)

    return planned, draw


def _rail_wires(work: WorkDir, region, settings: Settings, c, sec, frame: LocalFrame, meshes: list, rails: list,
                roads, decks: list) -> rail_wires.Built:
    """The overhead wires over the electric railways drawn near the route (`core.rail_wires`). The streets and buildings beside
    the route keep the masts off them: where they can't be read there are none. `decks`: the railways' own over the route, as
    drawn (`rail_and_paths.Built.decks`)."""
    doc = route_stage.rail_lines(work)
    if not rails or not rail_wires.wired(doc):
        return rail_wires.Built()
    try:  # the scenery stage's own boxes, so one read serves both
        source = getattr(region, "buildings", None)
        buildings = source(reach.scenery_box(c["xy"]), settings) if source is not None else []
        source = getattr(region, "streets", None)
        near = source(shapely.LineString(c["xy"]).buffer(streets_core.REACH_M).bounds, settings) if source is not None else []
    except Exception as e:  # noqa: BLE001 - any source failure costs the wires, not the track
        log.warning("no railway wires: what's beside the road is unavailable (%s: %s)", type(e).__name__, e)
        return rail_wires.Built()
    half = np.maximum(sec["half_left"], sec["half_right"]) + mesh.VERGE_M
    shut = [band for key in ("bridge", "tunnel") if key in c and np.asarray(c[key], bool).any()
            for band in streets_core.bands(c["xy"], c["heading"], -half, half, np.asarray(c[key], bool))]
    shut += section_stage.decks_over(work, railways=False)  # an electric railway's own bridge has its wires over it
    planned = rail_wires.plan(doc, c["xy"], roads, near or [], buildings or [], shapely.union_all(shut) if shut else None,
                              own=decks)
    return rail_wires.build(planned, frame, _TopNear(rails, frame, (railways.TRACK_PREFIX,)),
                            _TopNear(meshes, frame, ("1GRASS", *PAVED)), c["xy"])


def level_railways(dem, work: WorkDir, c, sec, region, settings: Settings):
    """`dem` with its ground level under the railways near the route (`core.rail_ground`) and their platforms
    (`core.platforms`), and dug out where the route passes under its own bridge, for this stage and the scenery's."""
    if race_track.venue(work) is not None:
        dem = bridges_core.UnderOwnDecks.of(dem, c, np.maximum(sec["half_left"], sec["half_right"]))
    doc = route_stage.rail_lines(work)
    half = np.maximum(sec["half_left"], sec["half_right"]) + mesh.VERGE_M
    level = rail_ground.level(dem, doc, c["xy"], half, TERRAIN_CORRIDOR_M)
    if doc is None or getattr(region, "platforms", None) is None or race_track.venue(work) is not None:
        return level
    try:
        found = region.platforms(shapely.LineString(c["xy"]).buffer(platforms.REACH_M).bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("railway platforms unavailable (%s: %s)", type(e).__name__, e)
        return level
    stood, stats = platforms.plan(found, doc, level.sample, c["xy"], _low_road(c, sec, level.sample))
    if found:
        log.info("railway platforms: %d planned, %s", len(stood), stats)
    return platforms.Ground(level, stood, c["xy"], half) if stood else level


def _low_road(c, sec, sample) -> shapely.Geometry:
    """The route's road and verges in plan, but for its bridges high enough to have a railway platform under them."""
    low = np.ones(len(c["s"]), bool)
    for a, b in bridges_core.rows(c):
        low[a:b + 1] = c["z"][a:b + 1] - sample(*c["xy"][a:b + 1].T) < platforms.UNDER_M
    return shapely.union_all(streets_core.bands(c["xy"], c["heading"], -sec["half_right"] - mesh.VERGE_M,
                                                sec["half_left"] + mesh.VERGE_M, low))


def _platforms(dem, region, settings: Settings, c, frame: LocalFrame, meshes: list, rails: list) -> platforms.Built:
    """The railway platforms `level_railways` planned, beside the lines as drawn."""
    stood = getattr(dem, "platforms", None)
    if not stood or not rails:
        return platforms.Built()
    try:
        buildings = region.buildings(reach.scenery_box(c["xy"]), settings) if region.buildings is not None else []
    except Exception as e:  # noqa: BLE001 - it only says where no shelter need be made up
        log.warning("no shelters on railway platforms: the buildings are unavailable (%s: %s)", type(e).__name__, e)
        buildings = [p.shape for p in stood]
    built = platforms.build(
        stood, frame, _TopNear(rails, frame, (railways.TRACK_PREFIX,)),
        _TopNear(meshes, frame, (*mesh.ROAD_PREFIXES, *stub_closures.GROUND_PREFIXES, *PAVED)),
        _TopNear(meshes, frame, (*mesh.ROAD_PREFIXES, *PAVED)), c["xy"], buildings)
    log.info("railway platforms: %s", built.stats)
    return built



def _railways(work: WorkDir, c, sec, frame: LocalFrame, meshes: list, footprint, banks: list) -> tuple[list, dict]:
    """The railway lines near the route (`core.railways`), on the ground and roads as built."""
    doc = route_stage.rail_lines(work)
    if doc is None:
        return [], {}
    half = np.maximum(sec["half_left"], sec["half_right"]) + mesh.VERGE_M
    decks = [shapely.LineString(c["xy"][a:b + 1]).buffer(float(half[a:b + 1].max()), cap_style="flat")
             for a, b in bridges_core.rows(c)]
    return railways.build_tracks(
        railways.tracks(doc, c["xy"], reach_m=min(railways.REACH_M, TERRAIN_CORRIDOR_M), roads=footprint, half=half), frame,
        _TopNear(meshes, frame, ("1GRASS",)), _TopNear(meshes, frame, (*mesh.ROAD_PREFIXES, *PAVED)), footprint,
        taken=shapely.unary_union(banks) if banks else None, decks=shapely.unary_union(decks) if decks else None)


PAVED = (kerbs_core.FOOTWAY,)  # a footpath: a railway crosses it as it does the road


def _mouths(found, plan, rings, c, sec) -> dict[str, np.ndarray] | None:
    """The side roads' mouths and the roundabouts' island sides as planned, per side (`junctions.masks`,
    `rb_core.masks`): the route's own bridges keep clear of them (`core.bridges`)."""
    out = None
    if found:
        out = junctions.masks(junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"],
                                               sec["half_right"], stubs=stubs.by_junction(plan)), c["s"])
    if rings:
        ring_masks = rb_core.masks(rings, c["s"])
        out = ring_masks if out is None else {k: out[k] | ring_masks[k] for k in "LR"}
    return out


def _floodways(work: WorkDir, c: dict) -> list[float]:
    """The stations of the floodways on the route (gates.json, `core.gates`), but for those on a bridge or in a tunnel,
    which carries the road over the water now."""
    found = route_stage.gates(work)
    if not found or not found.get("floodways"):
        return []
    s = np.asarray(c["s"], float)
    off = np.zeros(len(s), bool)
    for key in ("bridge", "tunnel"):
        off |= np.asarray(c[key], bool) if key in c else False
    at = gates_core.stations(found["floodways"], s, np.asarray(c["xy"], float), found.get("length_m") or float(s[-1]))
    out = []
    for st in at:
        if np.isfinite(st) and not off[int(np.argmin(np.abs(s - st)))] and (
                not out or st - out[-1] >= gates_core.MERGE_M):
            out.append(st)
    return out


def _speed_humps(work: WorkDir, job: Job, c, sec, rb, runs: list[dict], frame: LocalFrame, limits, rings: list[dict],
                 crossings: list[float]) -> tuple[speed_humps.Built, list[float]]:
    """The speed humps, raised tables and cushions on the road (`core.speed_humps`), and the stations of those with a hump
    sign. `rings`: the roundabouts the route goes round, whose own road is another mesh."""
    from mapcreator.pipeline import scenery_stage  # which imports this module

    found = route_stage.speed_humps_found(work)
    if not found["devices"]:
        return speed_humps.Built(), []
    s, xy = np.asarray(c["s"], float), np.asarray(c["xy"], float)

    def tags_at(i: int) -> dict:
        return runs[int(c["run"][i])].get("tags") or {}

    spawns = [float(s[int(np.argmin(np.hypot(*(xy - p).T)))]) for p in scenery_stage._spawn_xy(job, c, sec)]
    devices, left = speed_humps.plan(
        found, s, lambda r: junctions._station(xy, s, np.asarray(r["xy"], float), float(r["at_m"])), tags_at,
        np.asarray(limits, float), unsealed=sec["unsealed"] if "unsealed" in sec else None, spawns=spawns,
        rings=rb_core.cam_mask(rings, s) if rings else None)
    built = speed_humps.build(devices, rb, s, sec["half_left"], sec["half_right"], tags_at, frame)
    built.records += left
    if left:
        built.stats["left_out"] = len(left)
    if built.stats:
        log.info("speed humps: %s", built.stats)
    return built, speed_humps.signed(devices, crossings)


def _road_wear(work: WorkDir, job: Job, c, sec, rb, frame: LocalFrame, runs: list[dict], limits, limits_back, *, rings=(),
               humps=(), grids=(), crossings=None, decks=None, tun=None) -> road_wear.Built:
    """The wear on the route's own sealed road (`core.road_wear`). `humps` and `grids`: the stations of the speed humps and
    cattle grids built; `crossings`: the level crossings' stretches, per side (`railways.Plan.masks`)."""
    from mapcreator.pipeline import scenery_stage  # which imports this module

    s, n = np.asarray(c["s"], float), len(c["s"])
    clear, tracks_only = np.zeros(n, bool), np.zeros(n, bool)
    stretches = [(at - 6.0, at + 6.0) for at in humps] + [(at - 3.0, at + 3.0) for at in grids]
    fords = work.root / profile_stage.STAGE / gates_core.FORDS_FILE
    if fords.exists():
        stretches += [(f["from_s"], f["to_s"]) for f in work.read_json(profile_stage.STAGE, gates_core.FORDS_FILE)["fords"]
                      if "left_out" not in f]
    for a, b in stretches:
        clear |= (s >= a) & (s <= b)
    for b in decks.bridges if decks else ():
        (clear if b.get("timber") else tracks_only)[(s >= b["from_m"]) & (s <= b["to_m"])] = True
    if tun:
        clear[:-1] |= tun.shade()
        clear[1:] |= tun.shade()
    if rings:
        clear |= rb_core.cam_mask(rings, s)
    if crossings is not None:
        clear |= crossings["L"] & crossings["R"]
    if "paving" in sec:
        clear |= np.asarray(sec["paving"]) > 0
    nothing = np.zeros(n, bool)
    kerbed = np.maximum(sec["kerb_left"], sec["kerb_right"]) > 0 if "kerb_left" in sec else nothing
    return road_wear.build(
        rb, s, frame, runs=runs, run=c["run"], sealed=~np.asarray(sec["unsealed"], bool) if "unsealed" in sec else ~nothing,
        single=np.asarray(sec["style"]) == sec_core.STYLES.index("road_plain"),
        bare=sec["bare"] if "bare" in sec else nothing, kerbed=kerbed, oneway=_one_way(c, runs),
        curvature=c["curvature"], clear=clear, tracks_only=tracks_only, limits=limits, limits_back=limits_back,
        painted=section_stage.lanes(work)["stretches"], zones=section_stage.kerb_use(work), seed=scenery_stage._seed(job))


def furniture_mouths(*masks: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
    """Where no guide post, curve marker or sign stands, per side: the union of the given masks (side roads', ramps'
    and roundabouts' mouths, driveways' mouths, bridges' parapets), any of them None; None if all are."""
    given = [m for m in masks if m is not None]
    if not given:
        return None
    return {k: np.logical_or.reduce([np.asarray(m[k], bool) for m in given]) for k in "LR"}


def traced_lights(region, settings: Settings, c):
    """OpenStreetMap's street lights round the route, (e, n, height, arm) each; none where they can't be read."""
    source = getattr(region, "traced_lights", None)
    try:
        got = source(kerbs_core.stretch_boxes(c["xy"], np.ones(len(c["xy"]), bool)), settings) if source else None
    except Exception as e:  # noqa: BLE001 - the rule places them instead
        log.warning("OSM's street lights unavailable (%s: %s); spaced by the rule", type(e).__name__, e)
        got = None
    return () if got is None else got


def with_traced_lights(plan, credits: list, traced, c, sec, region, out: Path) -> tuple:
    """The street lights' `plan` and `credits` with OpenStreetMap's (`traced`) added where they run along the road, and
    the list of both written where a council's stand beside it too (`core.combined`)."""
    if not len(traced):
        return plan, credits
    councils = len(plan.columns) if plan is not None else 0
    plan = lights_core.with_traced(plan, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"], traced)
    if plan is None or len(plan.columns) == councils:
        return plan, credits
    combined.write(out, "street_lights", [
        combined.Item(shapely.Point(row[2:4]), credits if k < councils else [OSM_STREET_LIGHTS], {"height_m": float(row[4])})
        for k, row in enumerate(plan.columns)], region.to_lonlat())
    return plan, [*credits, OSM_STREET_LIGHTS]


def up_to_mouths_on_arcs(blocked: dict[str, np.ndarray], found, plan, rings, c, sec, *others) -> dict[str, np.ndarray]:
    """`blocked`, where no street light stands, but on a roundabout's arc only the side roads' mouths as paved, without
    their margin (`junctions.MOUTH_MARGIN_M`), the ring's own and `others` (the other masks in `blocked`). With the
    margin a town ring's arc had no room for a light between its mouths and its pram ramps (New Town, Hobart)."""
    s = c["s"]
    paved = junctions.masks(junctions.mouths(found, s, c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                             margin_m=0.0, stubs=stubs.by_junction(plan)), s) if found else None
    close = furniture_mouths(paved, rb_core.masks(rings, s), *others)
    arc = rb_core.cam_mask(rings, s)
    return {k: np.where(arc, close[k], blocked[k]) for k in "LR"}


def street_light_columns(region, settings: Settings, c) -> tuple:
    """The street light columns a government maps round the route, a row each (`Region.street_lights`), and their credits; none
    where the region has no such map, or it can't be read (the spacing rule lights the road then)."""
    source = getattr(region, "street_lights", None)
    if source is None:
        return (), []
    try:
        got = source(kerbs_core.stretch_boxes(c["xy"], np.ones(len(c["xy"]), bool)), settings)
    except Exception as e:  # noqa: BLE001 - the rule places them instead
        log.warning("mapped street lights unavailable (%s: %s); spaced by the rule", type(e).__name__, e)
        return (), []
    return (got, [region.street_lights_attribution]) if got is not None and len(got) else ((), [])


def speed_limits(region, settings: Settings, c, runs: list[dict], out=None):
    """The limits the furniture uses, forward and backward (`core.speed_zones`): the region's speed zones where they
    cover the route, OSM's `maxspeed` elsewhere. Returns (forward, backward, summary, credits): the summary None where
    the region has no speed zones (the MGA zones Victoria, NSW and WA aren't in), the credits those of the zones used. Without
    the zones (not configured, or the mirror can't be read) every limit is OSM's, with a warning where the route
    looks to be on a State road; the summary's `state` says which (`not_configured`, `unavailable` or `ok`). `out`: where
    to write them for the track's combined data (`core.combined`), where both were used."""
    from mapcreator.core import speed_zones

    osm = furniture.speed_limits(c["run"], runs)
    source = getattr(region, "speed_limits", None)
    if source is None:
        return osm, osm, None, []
    state_road = any((r.get("tags") or {}).get("highway") in STATE_ROAD_CLASSES or (r.get("tags") or {}).get("ref")
                     for r in runs)
    try:
        got = source(speed_zones.boxes(c["xy"]), settings)
    except Exception as e:  # noqa: BLE001 - the signs follow OSM instead
        log.warning("State roads' speed limits unavailable (%s: %s); speed signs and curve markers from OSM's "
                    "maxspeed", type(e).__name__, e)
        return osm, osm, {"state": "unavailable"}, []
    if got is None:
        if state_road:
            log.warning("no State roads' speed limits configured (speed_limits), though the route looks to be on a "
                        "State road; speed signs and curve markers from OSM's maxspeed")
        return osm, osm, {"state": "not_configured"}, []
    zones = list(got.zones)
    projected = speed_zones.project(c["s"], c["xy"], c["heading"], zones)
    forward, backward = speed_zones.merge(osm, projected)
    summary = {"state": "ok", **speed_zones.compare(c["s"], osm, projected,
                                                    names=[z.label for z in zones])}
    if out is not None:
        by = region.speed_limits_attributions

        def ends(a: int, b: int) -> tuple[float, float]:  # up to the next stretch's first station
            return float(c["s"][a]), float(c["s"][min(b + 1, len(c["s"]) - 1)])

        combined.write(out, "speed_limits", [
            combined.Item(combined.along(c["xy"], c["s"], *ends(a, b)),
                          [by[zones[projected.zone[a]].source] if projected.zone[a] >= 0 else OSM],
                          {"from_m": round(ends(a, b)[0], 1), "to_m": round(ends(a, b)[1], 1),
                           **{f"{k}_kmh": int(v[a]) for k, v in (("forward", forward), ("backward", backward))
                              if np.isfinite(v[a])}})
            for a, b in combined.runs(forward, backward, projected.zone)
            if np.isfinite(forward[a]) or np.isfinite(backward[a])], region.to_lonlat())
    used = {zones[k].source for k in np.unique(projected.zone[projected.covered])}
    return forward, backward, summary, [region.speed_limits_attributions[k] for k in sorted(used)]


def _road_guide(region, settings: Settings, c, runs: list[dict], limits, limits_back, limit_credits) -> dict:
    """The road's names, limits, school zones and speed cameras for the on-screen app (`core.road_guide`), and whose they are."""
    xy, s, source = np.asarray(c["xy"], float)[:, :2], c["s"], getattr(region, "speed_cameras", None)
    found = source(shapely.LineString(xy), settings) if source is not None else []
    cameras = road_guide.cameras(found, runs, c["run"], xy, s)
    credits = [OSM, *limit_credits, *[OSM_SPEED_CAMERAS] * bool(cameras)]
    return {"version": road_guide.FORMAT_VERSION, "credits": [a.line() for a in credits],
            "roads": road_guide.roads(runs, c["run"], s), "limits": road_guide.limits(limits, limits_back, s),
            "schools": road_guide.schools(runs, c["run"], s), "cameras": cameras}


def _signal_line_plan(work: WorkDir, job: Job, found, c, sec) -> list[dict]:
    """Where the stop and crossing lines at the route's traffic signals go (`core.signal_lines.plan`), kept off the side
    roads' bare carriageways."""
    sites = route_stage.signals(work, job)
    if not sites:
        return []

    def station(rec) -> float:
        return junctions._station(c["xy"], c["s"], np.asarray(rec["xy"], float), float(rec["at_m"]))

    bare = junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"], margin_m=0.0)
    return signal_lines.plan(sites, c["s"], c["heading"], bare, station,
                             crossings=[station(r) for r in route_stage.pedestrian_crossings(work, job)],
                             unsealed=sec["unsealed"] if "unsealed" in sec else None)


def _signal_lines(work: WorkDir, job: Job, planned, found, plan, c, sec, rb, frame: LocalFrame, meshes: list,
                  dividers) -> signal_lines.Built:
    """The lines at the traffic signals as painted: on the route, and on the side roads that have stubs."""
    if not planned:
        return signal_lines.Built([], {})
    sites = route_stage.signals(work, job)
    by_id = stubs.by_junction(plan)
    with_stub = [m for m in junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                             stubs=by_id) if m.junction.get("id") in by_id]
    reach = signals.LEG_CROSSING_M + signal_lines.MAPPED_BACK_M + 20.0
    road_top = stub_closures.TopSurface(meshes, frame, [(x - reach, y - reach, x + reach, y + reach)
                                                        for x, y in (site["xy"] for site in sites)],
                                        prefixes=mesh.ROAD_PREFIXES)
    return signal_lines.build(planned, sites, rb, c["s"], frame, mouths=with_stub, road_height=road_top,
                              dividers=dividers)


def _twin_m(rules) -> float:
    """How far from the middle each of the two lines between a wide road's two ways is (`LineRules.lanes_twin`); 0 for one."""
    return rules.apart_m if rules is not None and rules.lanes_twin else 0.0


def _unsigned(work: WorkDir, job: Job, found, c, runs, signs: list, give_way: GiveWay) -> list[dict]:
    """The give way or stop signs of the side roads with none mapped, in a country with a line at every one's mouth."""
    if not give_way.everywhere:
        return []
    return hold_lines.unsigned(found or [], signs, runs, lambda at_m: int(c["run"][np.argmin(np.abs(c["s"] - at_m))]),
                               give_way.lower_only, "stop" if give_way.stop else "give_way",
                               [site["xy"] for site in route_stage.signals(work, job)])


def _hold_lines(work: WorkDir, job: Job, found, plan, rings, c, sec, rb, frame: LocalFrame, meshes: list,
                runs, give_way: GiveWay = GiveWay()) -> hold_lines.Built:
    """The give way and stop lines away from the traffic signals (`core.hold_lines`): at the roundabouts as built, and
    where a sign is mapped, or in some countries at every public side road."""
    signs = [r for r in route_stage.signs(work, job).get("signs", []) if r["kind"] in ("give_way", "stop")]
    signs += _unsigned(work, job, found, c, runs, signs, give_way)
    if not signs and not rings:
        return hold_lines.Built([], {})
    s, xy = c["s"], c["xy"]
    mouths = junctions.mouths(found, s, xy, c["heading"], sec["half_left"], sec["half_right"], margin_m=0.0,
                              stubs=stubs.by_junction(plan)) if found else []
    surf = lane_marks._Surface(rb, s)
    where = {"two_way": np.array([hold_lines.both_ways(r["tags"]) for r in runs])[c["run"]],
             "sealed": ~np.asarray(sec["unsealed"], bool) if "unsealed" in sec else np.ones(len(s), bool)}

    def road(at_m: float):
        return hold_lines.paving(surf.p[:, -1], surf.p[:, 0], s, at_m)

    mapped = {r["id"]: r for r in route_stage.roundabouts(work, job)}
    lit = [site["xy"] for site in route_stage.signals(work, job)]
    legs = [leg for r in rings or [] if r["id"] in mapped for leg in hold_lines.ring_legs(
        mapped[r["id"]], r, xy, s, sec["half_left"], sec["half_right"], road, mouths=mouths, signals=lit, **where)]
    legs += hold_lines.sign_legs(signs, mouths, xy, s, c["heading"], sec["half_left"], sec["half_right"], road,
                                 taken={leg.record.get("junction") for leg in legs}, **where)
    if not legs:
        return hold_lines.Built([], {})
    reach = hold_lines.REACH_M + 15.0
    ends = [leg.line[0] for leg in legs]
    top = stub_closures.TopSurface(meshes, frame, [(e - reach, n - reach, e + reach, n + reach) for e, n in ends],
                                   prefixes=mesh.ROAD_PREFIXES)
    return hold_lines.build(legs, top, frame, give_way)


def _no_cams(rings, c, sec, rules) -> dict:
    """Where no curve markers stand, as `furniture.furniture` takes it: on a roundabout, and in some countries on a road
    with no centre line."""
    off = [rb_core.cam_mask(rings, c["s"])] if rings else []
    if not rules.chevrons_unlined and "own_lines" in sec:
        off.append(sec["own_lines"] == usual_roads.KINDS.index(usual_roads.NONE))
    return {"no_cams": np.logical_or.reduce(off)} if off else {}


def _no_posts(c, runs, rules) -> np.ndarray | None:
    """The stations on roads too minor for marker posts, where a country puts them on some classes only."""
    if not rules.post_roads and not rules.posts_from_kmh:
        return None
    return np.array([bool(rules.post_roads) and str(r["tags"].get("highway") or "").removesuffix("_link") not in rules.post_roads
                     or (usual_roads.limit_kmh(r["tags"]) or 1e3) < rules.posts_from_kmh for r in runs])[c["run"]]


def _no_edges(sec, rules) -> np.ndarray:
    """The stations with no painted edge lines: on streets with no lines at all, and where the country's rules have a
    centre line alone, or broken ones (`_centre_lines`), or a motorway's own (`core.motorways`)."""
    none = np.asarray(sec["bare"], bool) if "bare" in sec else np.zeros(len(sec["half_left"]), bool)
    if "own_lines" in sec:
        none = none | np.isin(sec["own_lines"], [usual_roads.KINDS.index(k) for k in (
            usual_roads.NONE, usual_roads.CENTRE, *_broken_edges(rules))])
    return none | np.asarray(sec["own_edges"], bool) if "own_edges" in sec else none


def _either(*masks: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
    """Stations per side in any of `masks`, or None without one."""
    masks = [m for m in masks if m is not None]
    return {k: np.logical_or.reduce([np.asarray(m[k], bool) for m in masks]) for k in "LR"} if masks else None


def _broken_edges(rules) -> tuple[str, ...]:
    return (usual_roads.BROKEN, usual_roads.EDGED) if rules.centre is not None and rules.centre.edges_broken else (
        usual_roads.BROKEN,)


def _centre_lines(work: WorkDir, region, c, sec, runs, rb, frame: LocalFrame, no_lines, mouths, limits, kerb=None,
                  beside=None) -> centre_lines.Built:
    """The country's own centre lines (`core.centre_lines`), but where lanes are painted one by one and where nothing is
    (`no_lines`). And the broken edge lines of a road too narrow for one, or of every road in some countries, but along
    `kerb`s and past what opens on each side (`beside`)."""
    (work.stage(STAGE) / centre_lines.FILE).unlink(missing_ok=True)
    rules = getattr(region, "rules", AUSTRALIA).centre
    if rules is None or limits is None or "own_lines" not in sec:
        return centre_lines.Built([])
    marked = np.isin(sec["own_lines"], [usual_roads.KINDS.index(k) for k in (usual_roads.CENTRE, usual_roads.EDGED)])
    for off in (sec["lane_marked"] if "lane_marked" in sec else None, no_lines):
        marked = marked if off is None else marked & ~np.asarray(off, bool)
    classes = [str(r["tags"].get("highway") or "") for r in runs]
    two_way = np.array([hold_lines.both_ways(r["tags"]) for r in runs])[c["run"]]
    kind = centre_lines.plan(c["s"], c["xy"], c["z"], (sec["half_left"] + sec["half_right"]) / 2, limits, marked,
                             rules.minor_too | centre_lines.major(classes)[c["run"]], rules, lane=~two_way, mouths=mouths)
    edges = {}
    for side in "LR":
        on = np.isin(sec["own_lines"], [usual_roads.KINDS.index(k) for k in _broken_edges(getattr(region, "rules", AUSTRALIA))])
        for off in (no_lines, beside[side] if beside is not None else None, kerb.kerbs.k[side] > 0 if kerb is not None else None):
            on = on if off is None else on & ~np.asarray(off, bool)
        edges[side] = on
    built = centre_lines.build(kind, limits, rb, c["s"], frame, rules, edges)
    if built.records:
        work.write_json(STAGE, centre_lines.FILE, {"version": centre_lines.FORMAT_VERSION, "metres": built.stats,
                                                   "drawn": built.records})
    return built


def _limits_back(sec, limits_back):
    """The limits of the traffic against the stations, for its signs: there's none on a motorway's carriageway."""
    return np.where(sec["own_edges"], np.nan, limits_back) if "own_edges" in sec and limits_back is not None else limits_back


def _one_way(c, runs) -> np.ndarray:
    """The stations whose traffic all goes as they run."""
    return np.array([kerbs_core._oneway(r["tags"]) for r in runs], bool)[np.asarray(c["run"], int)]


def _carriageways(c, runs) -> tuple[np.ndarray, list]:
    """The stations on one carriageway of a divided road, and the lines of the other one."""
    lines = [r.get("other_carriageway") or [] for r in runs]
    return (np.array([bool(v) for v in lines], bool)[np.asarray(c["run"], int)],
            [shapely.LineString(v) for r in lines for v in r])


def _recorded_signs(region, settings: Settings, c) -> posted_signs.Posted | None:
    """Every sign the road authority records near the route, or None where it records none, or they can't be read."""
    source = getattr(region, "posted_signs", None)
    try:
        return source(speed_zones_core.boxes(c["xy"]), settings) if source is not None else None
    except Exception as e:  # noqa: BLE001 - the signs OpenStreetMap maps stand instead
        log.warning("the road authority's own signs unavailable (%s: %s); regulatory signs from OpenStreetMap",
                    type(e).__name__, e)
        return None


def _town_names(region, settings: Settings, c, runs, limits, limits_back,
                recorded: posted_signs.Posted | None) -> list[posted_signs.Placed]:
    """The signs with a town's name to put up by the rule (`core.town_names.plan`): none on a road whose authority lists
    its own signs, those among them."""
    source = getattr(region, "places", None)
    listed = getattr(region, "posted_signs_with_names", ())
    if source is None or recorded is not None and any(r.source in listed for r in recorded.signs):
        return []
    lo, hi = c["xy"].min(axis=0) - town_names.REACH_M[1], c["xy"].max(axis=0) + town_names.REACH_M[1]
    return town_names.plan(source((*lo, *hi), settings), c["s"], c["xy"], c["heading"], limits, limits_back,
                           _one_way(c, runs), _seen_past_boards(c))


def _seen_past_boards(c) -> Callable[[int, int], bool]:
    """Whether a wide sign at a station, for the traffic going that way, is clear of the boards the track stage will put up
    for a timed run that way (`core.stage_boards`): both ways, whichever the track has. A circuit has none."""
    s = c["s"] - c["s"][0]
    off = [] if circuit.is_closed(c["xy"]) else stage_boards.keeps_wide_signs_off(float(s[-1]))

    def seen(i: int, facing: int) -> bool:
        d = s[i] if facing > 0 else s[-1] - s[i]
        return not any(a <= d <= b for a, b in off)

    return seen


def _distance_signs(region, settings: Settings, c, sec, runs, found, dem, limits, limits_back,
                    recorded: posted_signs.Posted | None) -> list[posted_signs.Placed]:
    """The green signs with the towns ahead to put up by the rule (`core.distance_signs.plan`), on a numbered road: none on
    a road whose authority lists its own signs, those among them. `found`: the side roads."""
    source = getattr(region, "places_ahead", None)
    listed = getattr(region, "posted_signs_with_names", ())
    numbers = [distance_signs.number_on(r["tags"].get("ref")) for r in runs]
    if source is None or not any(numbers) or recorded is not None and any(r.source in listed for r in recorded.signs):
        return []
    at = [numbers[k] for k in np.asarray(c["run"], int)]
    crossed = set()
    for j in found or []:
        other = distance_signs.number_on((j.get("tags") or {}).get("ref"))
        i = int(np.clip(np.searchsorted(c["s"], j["at_m"]), 0, len(at) - 1))
        if other and at[i] and other != at[i]:
            crossed.add(i)

    def ahead(i: int, facing: int, number: str) -> list:
        h = c["heading"][i]
        return source(tuple(c["xy"][i][:2]), (facing * np.cos(h), facing * np.sin(h)), number, settings)

    def room(i: int, side: str, width: float) -> bool:
        """Whether the ground from the verge out to the board's far post is within a metre of the road."""
        sign, half = (1.0, sec["half_left"][i]) if side == "L" else (-1.0, sec["half_right"][i])
        out = np.array([-np.sin(c["heading"][i]), np.cos(c["heading"][i])]) * sign
        p = c["xy"][i][:2] + (half + np.linspace(signs_core.SIGN_OFFSET_M, signs_core.SIGN_OFFSET_M + width, 4))[:, None] * out
        return bool(np.all(np.abs(dem.sample(*p.T) - c["z"][i]) <= 1.0))

    return distance_signs.plan(ahead, c["s"], c["xy"], limits, limits_back, numbers=at, crossed=crossed,
                               oneway=_one_way(c, runs), room=room, seen=_seen_past_boards(c))


def _beside_route(posts, c) -> list[tuple[int, str]]:
    """The nearest station to each post (e, n), and the side of the route it's on."""
    from scipy.spatial import cKDTree

    if not posts:
        return []
    at = np.asarray(posts, float)
    k = cKDTree(np.asarray(c["xy"], float)[:, :2]).query(at)[1]
    off, h = at - np.asarray(c["xy"], float)[k, :2], np.asarray(c["heading"], float)[k]
    left = np.cos(h) * off[:, 1] - np.sin(h) * off[:, 0] > 0
    return [(int(i), "L" if v else "R") for i, v in zip(k, left)]


def _surveyed_places(survey: road_survey.Along, masks: dict, behind: dict | None, c, sec, meshes: list,
                     frame: LocalFrame, fixed: dict[str, np.ndarray],
                     shoulder: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`roadside.guard_rails(behind=)` with the surveyed barriers' own distances from the road, standing on the ground
    built. `behind`, a kerbed road's, goes first. One coded only by how far out it is comes in towards the road where the
    ground out there is much above or below the road's edge, and the barrier either side of it bends in with it
    (`road_survey.on_level`): the survey's band is 1 to 5 m, and a real one stands on the level part. So does one of
    OSM's, whose distance is a guess too. It also comes in to meet a bridge's parapet or a tunnel's wall (`fixed`, per
    side: the stations with one), and none stands on a sealed shoulder (`shoulder`: `shoulders.widths`) unless it's coded
    or surveyed that near."""
    s, xy, nrm = c["s"], c["xy"], cl.normals(c["heading"])
    half = {"L": sec["half_left"], "R": sec["half_right"]}
    slope = {"L": sec["slope_left"], "R": sec["slope_right"]}
    beyond = road_survey.beyond_edge(s, survey, half)
    out = {}
    for k, sign in (("L", 1.0), ("R", -1.0)):
        kerbed = behind[k] if behind is not None else (np.full(len(s), np.nan), np.full(len(s), np.nan))
        off, up = (np.array(a, float) for a in kerbed)
        least = shoulders.behind(shoulder[k])
        mapped = np.isfinite(survey.mapped[k])
        beyond[k] = np.where(survey.traced[k], np.maximum(beyond[k], least), beyond[k])
        beyond[k] = road_survey.flared(s, masks[k], beyond[k], mapped, least)
        # A rail that only the ground's slope puts there stands behind the shoulder too.
        beyond[k] = np.where(np.isnan(beyond[k]) & (shoulder[k] > 0), least, beyond[k])
        mapped &= ~survey.traced[k]
        beyond[k] = np.where(mapped, beyond[k], road_survey.towards(s, beyond[k], fixed[k]))
        rows = np.flatnonzero(masks[k] & np.isfinite(beyond[k]) & ~np.isfinite(off) & ~fixed[k])
        if len(rows):
            reach = float(np.max(half[k][rows] + beyond[k][rows])) + 1.0
            groups = np.split(xy[rows], np.arange(100, len(rows), 100))
            top = stub_closures.TopSurface(meshes, frame, [(*g.min(axis=0) - reach, *g.max(axis=0) + reach) for g in groups])

            def rise(at, d, k=k, sign=sign, top=top):
                """The ground `d` metres beyond the edge at stations `at`, over the road's edge there."""
                pts = xy[at] + nrm[at] * (sign * (half[k][at] + d))[:, None]
                return top(pts[:, 0], pts[:, 1]) - (c["z"] - slope[k] * half[k])[at]

            off[rows] = road_survey.on_level(s, rows, beyond[k][rows], mapped[rows], rise, least[rows])
            up[rows] = rise(rows, off[rows])
            lost = rows[~np.isfinite(up[rows])]  # no ground there: on the verge's own slope
            up[lost] = -off[lost] * roadside.VERGE_FALL
        out[k] = (off, up)
    return out


def _combined_barriers(work: WorkDir, region, c, sec, masks: dict, traced: dict, kinds: dict, behind: dict | None,
                       apart: np.ndarray) -> list[combined.Item]:
    """The safety barriers as built on a road with some of OSM's (`traced`), for the track's combined data
    (`core.combined`): those, and the rails the ground's slope alone put there, credited to the heights they came from.
    Not a bridge's own (`apart`), which are there because the bridge is."""
    from mapcreator.providers.base import Attribution

    path = work.root / profile_stage.STAGE / "attributions.json"
    heights = [Attribution(**a) for a in work.read_json(profile_stage.STAGE, "attributions.json")] if path.exists() else []
    look = {v: k for k, v in road_survey.CODES.items()}
    places = roadside.rail_places(c["xy"], c["heading"], sec["half_left"], sec["half_right"], behind)
    items = []
    for k, side in (("L", "left"), ("R", "right")):
        on = np.asarray(masks[k], bool) & (traced[k] | ~apart)
        for a, b in combined.runs(on, traced[k], kinds[k]):
            if on[a] and b > a:
                items.append(combined.Item(
                    shapely.LineString(places[k][a:b + 1]).simplify(0.05),
                    [OSM_ROAD_BARRIERS] if traced[k][a] else heights,
                    {"kind": look[int(kinds[k][a])], "side": side, "place": None if traced[k][a] else "estimated"}))
    return items


def _short_of_legs(behind: dict | None, sec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`roadside.guard_rails(behind=)` with every rail short of half way to another leg of the route beside it
    (`own_legs.barrier_beyond`), at the height it had on the verge or behind the footpath."""
    out = {}
    for k, name in (("L", "left"), ("R", "right")):
        half, leg = sec[f"half_{name}"], sec[f"leg_{name}"]
        off, up = (np.array(a, float) for a in behind[k]) if behind is not None else np.full((2, len(half)), np.nan)
        was = np.where(np.isfinite(off), off, roadside.RAIL_OFFSET_M)
        now = own_legs.barrier_beyond(half, leg, was)
        moved = now < was
        up = np.where(moved & ~np.isfinite(off), -now * roadside.VERGE_FALL, up)
        out[k] = (np.where(moved, now, off), up)
    return out


def _posted_signs(region, settings: Settings, c, found, limits, back, runs=()):
    """The road authority's own speed signs along the route (`core.posted_signs`): what the furniture draws instead of its
    made-up ones, a summary, and the credits of those drawn. (None, None, []) where the region has none, or no mirror is
    configured; a mirror that can't be read leaves the made-up signs, with a warning."""
    source = getattr(region, "posted_signs", None)
    if source is None:
        return None, None, []
    try:
        got = source(speed_zones_core.boxes(c["xy"]), settings)
    except Exception as e:  # noqa: BLE001 - the signs are made up from the limits instead
        log.warning("the road authority's own signs unavailable (%s: %s); speed signs made up where the limit changes",
                    type(e).__name__, e)
        return None, {"state": "unavailable"}, []
    if got is None:
        return None, None, []
    others = [shapely.LineString(j["line"]) for j in found or [] if len(j.get("line") or ()) >= 2]
    divided, beside = _carriageways(c, runs) if runs else (None, [])
    placed = posted_signs.match(got.signs, c["s"], c["xy"], c["heading"], others + beside,
                                oneway=_one_way(c, runs) if runs else None, divided=divided)
    boards, stats = posted_signs.speed_boards(placed, c["s"], limits, back)
    complete = posted_signs.complete_at(c["xy"], got.complete)
    credits = [region.posted_signs_attributions[k] for k in sorted({q.sign.source for q in placed})] if boards else []
    return (boards, complete), {"state": "ok", "near": len(got.signs), **stats}, credits


def _combined_signs(region, c, boards, made_up, limit_credits: list) -> list[combined.Item]:
    """The speed signs drawn, for the track's combined data: the authority's own (`boards`), and those made up from the
    road's limits (`made_up`: station, facing, limit), which are OSM's but where a speed zone (`limit_credits`) covers it.
    An own sign whose record gives no limit reads the road's, so it has both credits."""
    limits = [OSM, *limit_credits]

    def item(i: int, facing: int, value: int, credits: list, kind: str) -> combined.Item:
        return combined.Item(shapely.Point(c["xy"][i]), credits,
                             {"at_m": round(float(c["s"][i]), 1), "faces": "forward" if facing > 0 else "backward",
                              "limit_kmh": int(value), "kind": kind})

    own = [item(b.station, b.facing, b.value,
                [region.posted_signs_attributions[b.source], *(limits if b.borrowed else ())], b.kind) for b in boards]
    return own + [item(i, facing, value, limits, "made up") for i, facing, value in made_up]


def _combined_boards(region, drawn: list[dict], real: list[dict], recorded: posted_signs.Posted | None
                     ) -> list[combined.Item]:
    """The signs drawn other than speed signs, for the track's combined data: OpenStreetMap's (`drawn`, `core.signs`'
    records), the road authority's own (`real`, `core.sign_boards`' records of `recorded`), and among those the made-up
    ones with a town's name, those at school zones and those at a motorway's exits."""
    by_id = {r.id: r for r in recorded.signs} if recorded is not None else {}
    return [combined.Item(shapely.Point(r["e"], r["n"]), [OSM], {"kind": r["kind"]}) for r in drawn if "e" in r] + [
        combined.Item(shapely.Point(by_id[r["id"]].xy), [region.posted_signs_attributions[by_id[r["id"]].source]],
                      {"kind": by_id[r["id"]].kind, "faces": r["faces"]}) for r in real if r["id"] in by_id] + [
        combined.Item(shapely.Point(r["e"], r["n"]), [OSM if _at_school(r) or r["id"].startswith(motorway_signs.KIND) else OSM_PLACES],
                      {"kind": "made up", "faces": r["faces"]}) for r in real if r["id"] not in by_id and "e" in r]


def _at_school(record: dict) -> bool:
    return record["id"].startswith(school_zones.KINDS)


def _closure_picture(region, name: str, image):
    """A closure's texture as a region needs it: the sign in its country's words, and words that read the right way."""
    rules = getattr(region, "rules", AUSTRALIA)
    drawn = closures_core.atlas(rules.closed_words, rules.closed_notice)
    return keep_right.drawn(region, name, drawn.image if name == closures_core.TEXTURE else image, drawn.cells)


def _signals(work: WorkDir, job: Job, found, plan, c, sec, frame: LocalFrame, runs,
             blocked: dict[str, np.ndarray] | None, kerb: _Kerbed | None = None,
             clear: dict[str, np.ndarray] | None = None, blade=AUSTRALIA.street_names) -> signals.Built:
    """The traffic signals along the route and the street-name blades at its named junctions (`core.signals`), their
    corners set by the side roads' mouths as built (with their stubs' flares) and kept clear of `blocked`, the stations
    where no furniture stands, and behind the sealed shoulders (`clear`: `shoulders.posts`)."""
    sites = route_stage.signals(work, job)
    mouth_list = junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                  stubs=stubs.by_junction(plan)) if found else []

    def station(rec) -> float:
        return junctions._station(c["xy"], c["s"], np.asarray(rec["xy"], float), float(rec["at_m"]))

    blade_sites = signals.blades_for(found, c["s"], c["xy"], c["heading"], c["run"], runs, station)
    road = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                         sec["slope_left"], sec["slope_right"], kerb.kerbs if kerb is not None else None, clear)
    return signals.build(sites, blade_sites, road, frame, mouths=mouth_list, blocked=blocked, station_of=station,
                         cycling=job.signals == Signals.CYCLING, blade=blade)


def _signs(work: WorkDir, job: Job, found, plan, c, sec, frame: LocalFrame, meshes: list, dem, drive: list,
           blocked: dict[str, np.ndarray] | None, sig: signals.Built, kerb: _Kerbed | None = None,
           ramp_zone=None, recorded: posted_signs.Posted | None = None, speed=(),
           oneway=None, no_yield=None, carriageways=(None, ()),
           clear: dict[str, np.ndarray] | None = None, names: list = (),
           standing: list = (), yards=None, look: str = "",
           paint=AUSTRALIA.zebra, runs=(), give_way: GiveWay = GiveWay(),
           crossing=AUSTRALIA.crossing) -> tuple[signs_core.Built, sign_boards.Built]:
    """The regulatory signs and zebra crossings (`core.signs`): on the route's verge clear of `blocked` and
    behind its sealed shoulders (`clear`), as the signals' posts are; beside the side roads that have stubs, outside every side road's and driveway's carriageway
    and stub, and off the pram ramps (`ramp_zone`); on the signals' and blades' posts where theirs would stand beside
    one; standing on the ground built (`meshes`), the zebras on the road's surface. And the signs the road authority
    records one by one (`recorded`, `core.sign_boards`), which replace some of those kinds where it has them all, clear
    of its speed signs (`speed`: station and side of each). `names`: the made-up signs with a town's name
    (`core.town_names`); `standing`: where the furniture's signs stand; `yards`: the ground map's streets and
    paths beside the route, which the side roads' signs keep off; `look`: how the country's signs look; `paint`: the colour of its
    zebras; `give_way`: whether a side road with no sign mapped has a STOP all the same (`GiveWay.stop`); `crossing`: what
    a zebra has besides its stripes."""
    doc = route_stage.signs(work, job)
    if give_way.stop:
        doc = {**doc, "signs": [*doc.get("signs", []), *_unsigned(work, job, found, c, runs, doc.get("signs", []), give_way)]}
    mine = recorded.signs if recorded is not None else []
    if recorded is not None:
        doc = sign_boards.without_replaced(doc, recorded.complete_rules)
    nothing = sign_boards.Built([], None, {})
    if not doc.get("signs") and not doc.get("zebras") and not mine and not names:
        return signs_core.Built([], None, {}), nothing
    by_id = stubs.by_junction(plan)
    every = junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                             stubs=by_id) if found else []
    with_stub = {m.junction["id"]: m for m in every if m.junction.get("id") in by_id}
    keep_out = [m.corridor(signs_core.SIDE_CLEAR_M) for m in every + list(drive)]
    if ramp_zone is not None:
        keep_out.append(ramp_zone)
    reach = signs_core.REACH_M + signs_core.MAX_SHIFT_M + 20.0
    areas = [(x - reach, y - reach, x + reach, y + reach)
             for x, y in (r["xy"] for r in doc.get("signs", []) + doc.get("zebras", []))]
    boards, left_out = [], {}
    if mine:
        others = [shapely.LineString(j["line"]) for j in found or [] if len(j.get("line") or ()) >= 2]
        boards, left_out = sign_boards.sort_out(mine, c["s"], c["xy"], c["heading"],
                                                {k: m.line for k, m in with_stub.items()},
                                                others + list(carriageways[1]), oneway, no_yield, carriageways[0])
        doc = sign_boards.without_doubled(doc, boards, c["heading"])
        areas += [(x - reach, y - reach, x + reach, y + reach)
                  for x, y in (b.placed.sign.xy for b in boards if b.junction is not None)]
    streets, paved = _off_paved(yards, areas)
    if streets is not None:
        keep_out.append(streets)
    ground = stub_closures.TopSurface(meshes, frame, areas)
    road_top = stub_closures.TopSurface([m for m in meshes if m.name.startswith(mesh.ROAD_PREFIXES)], frame, areas)

    def height(e, n):
        h = ground(e, n)
        return np.where(np.isfinite(h), h, dem.sample(e, n))

    def station(rec) -> float:
        return junctions._station(c["xy"], c["s"], np.asarray(rec["xy"], float), float(rec["at_m"]))

    road = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                         sec["slope_left"], sec["slope_right"], kerb.kerbs if kerb is not None else None, clear)
    built = signs_core.build(doc, road, frame, mouths=with_stub, all_mouths=every, keep_out=keep_out, blocked=blocked,
                             posts=sig.posts, height=height, road_height=road_top, station_of=station, paved=paved,
                             look=look, paint=paint, crossing=crossing)
    boards += sign_boards.named(names)
    if not boards:
        return built, nothing
    real = sign_boards.build(boards, road, frame, mouths=with_stub, keep_out=keep_out, blocked=blocked, posts=sig.posts,
                             speed=speed, standing=[(r["e"], r["n"]) for r in built.records if "e" in r] + list(standing),
                             height=height, paved=paved)
    real.stats |= left_out
    return built, real


def _bus_stops(work: WorkDir, job: Job, c, sec, frame: LocalFrame, meshes: list, dem, blocked: dict | None,
               rails: dict, kerb: _Kerbed | None, posts: list,
               clear: dict[str, np.ndarray] | None = None, words=bus_core.WORDS) -> bus_core.Built:
    """The bus stops (`core.bus_stops`) as the section stage planned them, clear of `blocked` (the mouths the signals'
    posts keep out of), the guard rails, the sealed shoulders (`clear`: `shoulders.posts`) and `posts` already standing,
    on the ground built. `words`: on their signs."""
    planned = section_stage.bus_stops(work, job)
    if not planned or not planned["stops"]:
        return bus_core.Built([], None, {})
    road = section_stage.verge_road(c, sec, kerb.kerbs if kerb is not None else None, clear)
    at = [road.xy[road.index(sp["station_m"])] for r in planned["stops"] for sp in r.get("spots") or []]
    reach = float(max(sec["half_left"].max(), sec["half_right"].max())) + 20.0
    ground = stub_closures.TopSurface(meshes, frame, [(x - reach, y - reach, x + reach, y + reach) for x, y in at],
                                      prefixes=stub_closures.GROUND_PREFIXES + (kerbs_core.FOOTWAY,))

    def height(e, n):
        h = ground(e, n)
        return np.where(np.isfinite(h), h, dem.sample(e, n))

    return bus_core.build(planned, road, frame, blocked=blocked, no_shelter=rails, posts=posts, height=height, words=words)


def _area(meshes) -> float:
    """The plan area (square metres) of meshes' triangles, in AC axes (x, z)."""
    total = 0.0
    for m in meshes:
        t = np.asarray(m.positions, float)[np.asarray(m.triangles)][:, :, [0, 2]]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        total += float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)
    return total


def _parking(work: WorkDir, c, sec, frame: LocalFrame, rb, runs: list[dict], kerb: _Kerbed | None, found, plan,
             post_mouths: dict | None, posts: list, turn_signs: list) -> parking_core.Built:
    """The parking bays, yellow lines and parking signs along the kerbs (`core.parking`), from the section stage's zones:
    the paint on the road and channel of the ribbon as built, clear of driveways' crossings, pram ramps and side
    roads' mouths; the posts on the footpath, clear of those and of `post_mouths` (where the signals' posts keep out),
    and of `posts` already standing ((e, n) each), and out of the line of sight to the no-turn signs, `turn_signs`."""
    zones = section_stage.kerb_use(work)
    if kerb is None or not zones:
        return parking_core.Built([], None, {})
    s = np.asarray(c["s"], float)
    oneway = np.array([kerbs_core._oneway(r["tags"]) for r in runs], bool)[np.asarray(c["run"], int)]

    def flow_of(side):
        return lambda st: 1 if side == "L" or oneway[int(np.clip(np.searchsorted(s, st), 0, len(s) - 1))] else -1

    flow = {side: flow_of(side) for side in "LR"}
    tight = junctions.masks(junctions.mouths(found, s, c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                             stubs=stubs.by_junction(plan), margin_m=0.0), s) if found else None
    paint_blocked = {}
    for side in "LR":
        blocked = (kerb.x[side] > 0) | (kerb.p[side] > 0) | (kerb.kerbs.k[side] < 0.99)
        if tight is not None:
            blocked |= tight[side]
        paint_blocked[side] = blocked
    post_blocked = {side: paint_blocked[side] | (post_mouths[side] if post_mouths is not None else False)
                    for side in "LR"}
    post_plan = parking_core.post_plan(zones, flow)
    b = parking_core.builder(parking_core.panel_keys(post_plan))
    painted = parking_core.paint(b, zones, rb, s, kerb.kerbs.k, paint_blocked)
    road = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                         sec["slope_left"], sec["slope_right"], kerb.kerbs)
    signed = parking_core.signs(b, post_plan, road, flow, post_blocked, posts, turn_signs)
    stats = {"zones": len(zones), "bays": painted.bays, "bay_zones": painted.bay_zones,
             "yellow_m": round(painted.yellow_m, 1), "bay_lines_m": round(painted.lines_m, 1), "posts": signed.posts,
             "panels": signed.panels, "posts_left_out": signed.left_out}
    out = parking_core.meshes(b, frame)
    stats["vertices"] = int(sum(len(m.positions) for m in out))
    return parking_core.Built(out, b.tex, stats, signed.records)


def mapped_fences(region, settings: Settings, c, sec) -> tuple[list, shapely.Geometry]:
    """The region's mapped fences, walls and hedges (`core.mapped_fences.Mapped`) near enough to the route to be built, and
    the ground they're built in. What can't be read costs the fences, not the track."""
    near = shapely.LineString(c["xy"]).buffer(
        mapped_core.REACH_M + float(max(np.max(sec["half_left"]), np.max(sec["half_right"]))))
    if getattr(region, "fences", None) is None:
        return [], near
    try:
        found = region.fences(near.bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("no mapped fences (%s: %s)", type(e).__name__, e)
        return [], near
    shapely.prepare(near)
    return [f for f in found if near.intersects(f.line)], near


def field_edge_lines(work: WorkDir) -> list[shapely.LineString]:
    """The hedges, walls and fences made up along fields (`core.field_edges`), as the mesh stage planned them."""
    if not (work.stage(STAGE) / FIELD_EDGES).exists():
        return []
    return [shapely.LineString(line) for line in work.read_json(STAGE, FIELD_EDGES)["lines"]]


def court_fences(region, settings: Settings, c, mapped: list) -> list:
    """The fences round the tennis courts beside the route that have none `mapped` (`core.sports_grounds.fences`)."""
    return sports_grounds.fences(mapped_sports_grounds(region, settings, c["xy"]), [f.line for f in mapped])


def _mapped_fences(region, settings: Settings, c, sec, kerbs, frame: LocalFrame, state: str, meshes: list, *, zones: list,
                   blocked: np.ndarray, yards: list = (), gmap=None, signs: list = ()) -> tuple[mapped_core.Built, list]:
    """The fences, walls and hedges mapped beside the route (`core.mapped_fences`), on the ground as built, and the
    post-and-wire ones as `fences.Run`s. `kerbs`: the kerbs and footpaths as built, or None; `state`: the police cars' code;
    `zones` and `blocked` as `_fences` has them; `yards`: the lines of those made up between houses (`core.yard_fences`),
    built with the mapped ones, as tennis courts' are, and those along fields (`core.field_edges`), which `gmap`'s ground
    classes find; `signs`: those they stand behind (`mapped_core.placed`). What can't be read costs the fences, not the
    track."""
    found, corridor = mapped_fences(region, settings, c, sec)
    courts = court_fences(region, settings, c, found)
    fields = getattr(region, "field_edges", None) if gmap is not None and len(gmap) else None
    if not (found or yards or courts or fields):
        return mapped_core.Built(), []
    footprints = []
    if region.buildings is not None:
        try:
            footprints = region.buildings(reach.scenery_box(c["xy"]), settings)
        except Exception as e:  # noqa: BLE001 - nor do the buildings
            log.warning("mapped fences not matched to the buildings: footprints unavailable (%s: %s)", type(e).__name__, e)
    along = []
    if fields is not None:
        edges = fields(tuple(c["xy"][len(c["xy"]) // 2]))
        along = field_edges.plan(c, sec, edges, gmap.classes, found, footprints, blocked)
        found = [*found, *along]
    settled = mapped_core.settled(found, c["xy"], footprints, state) + [mapped_core.made_up(line, state) for line in yards]
    settled += [mapped_core.round_a_court(line, sports_grounds.FENCE_M) for line in courts]
    if not settled:
        return mapped_core.Built(), []
    verge = {side: np.full(len(c["s"]), mesh.VERGE_M) for side in "LR"}
    if kerbs is not None:
        ribbon = kerbs.ribbon()
        verge = {side: np.where(np.isfinite(w), w, mesh.VERGE_M)
                 for side, w in (("L", ribbon["path_l"][0]), ("R", ribbon["path_r"][0]))}
    zones = [z for z in zones if z is not None] + [p.buffer(-mapped_core.INTO_M) for p in footprints if corridor.intersects(p)]
    placed, stats = mapped_core.placed(settled, c, sec, verge, shapely.unary_union(zones) if zones else None, blocked,
                                       np.array(signs, float).reshape(-1, 3))
    built = mapped_core.build(placed, frame, _TopNear(meshes, frame, ("1GRASS",)))
    built.stats = stats | built.stats
    built.fields = [np.round(shapely.get_coordinates(f.line), 2).tolist() for f in along]
    return built, mapped_core.wires(placed, c)


def _fences(region, settings: Settings, c, sec, frame: LocalFrame, gmap, meshes: list, water, *, zones: list,
            blocked: np.ndarray, mapped=(), drives=()) -> tuple[fences_core.Built, list]:
    """The post-and-wire fences: those between the road and the paddocks beside it (`_paddock_fences`), and the `mapped`
    ones, on the ground as built, and the land parcels' credits where they gave any. `drives`: the driveways, tracks and
    service roads leaving the road, which go through them by a gate (`core.farm_gates`)."""
    known = gmap if gmap is not None and len(gmap) else None  # a map of driveways alone says nothing of the paddocks
    planned, credits = _paddock_fences(region, settings, c, sec, known, water, zones=zones, blocked=blocked)
    if not planned.runs:
        credits = []
    planned, gates = farm_gates.in_fences(planned, drives, c)
    known = {g.node for g in gates if g.node is not None}
    gates += [g for g in farm_gates.mapped(drives, c, sec, blocked) if g.node not in known]
    planned.runs += mapped
    if not planned.runs and not gates:
        return fences_core.Built([], [], planned.stats), []
    ground = _TopNear(meshes, frame, ("1GRASS",))
    pieces, records = farm_gates.build(gates, ground)
    built = fences_core.build(planned, frame, ground, _TopNear(meshes, frame, mesh.ROAD_PREFIXES), pieces)
    if records:
        built.stats |= {"gates": {"mapped": sum("node" in r for r in records),
                                  "estimated": sum("estimate" in r for r in records)}}
    built.gates = records
    return built, credits if built.meshes else []


def _paddock_fences(region, settings: Settings, c, sec, gmap, water, *, zones: list, blocked: np.ndarray
                    ) -> tuple[fences_core.Plan, list]:
    """The fences between the road and the paddocks beside it (`core.fences`), from the region's land parcels and ground
    classes, and the parcels' credits. `zones`: ground kept clear (side roads, driveways and the rest; None among them is
    skipped); `blocked`: stations with none beside them. A source that can't be read costs the fences, not the track."""
    none = fences_core.Plan([], {})
    if gmap is None:
        return replace(none, stats={"off": "no_ground_classes"}), []
    farmed = fences_core.farmed_stations(c, sec, gmap.classes) & ~blocked
    if not farmed.any():
        return replace(none, stats={"off": "no_farmland"}), []
    reach_m = float(max(sec["half_left"].max(), sec["half_right"].max())) + fences_core.MAX_EDGE_M
    boxes = kerbs_core.stretch_boxes(c["xy"], farmed, chunk_m=1500.0, margin_m=reach_m + 5.0)
    try:
        lots, credits = section_stage.read_parcels(region, settings, boxes)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("no paddock fences: land parcels unavailable (%s: %s)", type(e).__name__, e)
        return replace(none, stats={"off": "parcels_unavailable"}), []
    if not lots:
        return replace(none, stats={"off": "no_parcels"}), []
    lots = list({shapely.to_wkb(p): p for p in lots}.values())  # one in two boxes comes twice
    corridor = shapely.LineString(c["xy"]).buffer(reach_m)
    zones = [z for z in zones if z is not None] + [w.polygon.buffer(fences_core.WATER_CLEAR_M) for w in water]
    sea = [w.polygon for w in water if w.kind == "SEA"]
    middles = None
    if region.buildings is not None:
        try:  # the scenery stage's own box, so one read serves both
            footprints = region.buildings(reach.scenery_box(c["xy"]), settings)
            middles = shapely.get_coordinates(shapely.centroid(footprints))
            shapely.prepare(corridor)
            zones += [p.buffer(fences_core.BUILDING_CLEAR_M) for p in footprints if corridor.intersects(p)]
        except Exception as e:  # noqa: BLE001 - a fence may then touch a shed or stand by a park
            log.warning("fences not kept off buildings or out of towns: footprints unavailable (%s: %s)", type(e).__name__, e)
    planned = fences_core.plan(c, sec, lots, gmap.classes, blocked=blocked, buildings=middles,
                               keep_out=shapely.unary_union(zones) if zones else None,
                               sea=shapely.unary_union(sea) if sea else None)
    return planned, credits


class _TopNear:
    """`stub_closures.TopSurface` for points spread along a whole route: a call looks only at the meshes near its own
    points, a block at a time, and a block once looked at is kept for the next call. The meshes mustn't change
    meanwhile."""

    BLOCK_M = 100.0

    def __init__(self, meshes: list, frame: LocalFrame, prefixes: tuple[str, ...], block_m: float = BLOCK_M):
        self.frame, self.prefixes, self.BLOCK_M = frame, prefixes, block_m
        self.meshes = [m for m in meshes if m.name.startswith(prefixes) and len(m.positions)]
        self.lo = np.array([m.positions[:, [0, 2]].min(axis=0) for m in self.meshes]).reshape(-1, 2)
        self.hi = np.array([m.positions[:, [0, 2]].max(axis=0) for m in self.meshes]).reshape(-1, 2)
        self.blocks: dict[tuple[int, int], stub_closures.TopSurface] = {}

    def __call__(self, e, n) -> np.ndarray:
        e, n = np.asarray(e, float), np.asarray(n, float)
        out = np.full(e.size, np.nan)
        x, y = e.ravel(), n.ravel()
        blocks, which = np.unique(np.floor(np.column_stack([x, y]) / self.BLOCK_M).astype(np.int64), axis=0,
                                  return_inverse=True)
        for k, block in enumerate(map(tuple, blocks.tolist())):
            here = which.ravel() == k
            out[here] = self._block(block)(x[here], y[here])
        return out.reshape(e.shape)

    def _block(self, block: tuple[int, int]) -> stub_closures.TopSurface:
        if block not in self.blocks:
            x, y = block[0] * self.BLOCK_M, block[1] * self.BLOCK_M
            box = (x - 1.0, y - 1.0, x + self.BLOCK_M + 1.0, y + self.BLOCK_M + 1.0)
            corners = self.frame.to_ac(np.array(box[::2]), np.array(box[1::2]), np.zeros(2))[:, [0, 2]]
            a, b = corners.min(axis=0), corners.max(axis=0)
            near = np.flatnonzero((self.lo <= b).all(axis=1) & (self.hi >= a).all(axis=1))
            self.blocks[block] = stub_closures.TopSurface([self.meshes[i] for i in near], self.frame, [box],
                                                          self.prefixes, only_inside=True)
        return self.blocks[block]


def frame_for(xy: np.ndarray, z: np.ndarray, joined: joins.Joins | None = None) -> LocalFrame:
    if joined is not None and joined.frame is not None:  # the one the roads of a network share
        return joined.frame
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return LocalFrame(e0=float(round((lo[0] + hi[0]) / 2)), n0=float(round((lo[1] + hi[1]) / 2)),
                      h0=float(math.floor(np.nanmin(z))))


def _asked_once(region):
    """The region, asking for its mapped water once however often the ground is built again: a source that's down is
    waited for each time it's asked."""
    if getattr(region, "waterways", None) is None:
        return region
    asked: list = []

    def waterways(*args):
        if not asked:
            asked.append(region.waterways(*args))
        return asked[0]

    return replace(region, waterways=waterways)


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    region = _asked_once(job_region(job.waypoints))
    combined.clear(work.stage(STAGE))
    c = work.arrays(profile_stage.STAGE, "centreline.npz")
    sec = work.arrays(section_stage.STAGE, "section.npz")
    dem = region.elevation(settings)
    dem.load_corridor(c["xy"], profile_stage.CORRIDOR_M)
    dem = level_railways(coarse_ground.to_road(dem, c), work, c, sec, region, settings)
    stays = _stays(region, settings, work, c, dem)

    joined = joins.load(work)
    frame = frame_for(c["xy"], c["z"], joined)
    gmap, ground_note = _ground(region, c, settings, dem, race=race_track.venue(work) is not None, joined=joined)
    sand, city, mapped, path_credits = [], None, [], []
    if race_track.venue(work) is None:
        sand = mapped_sand(region, settings, c["xy"], gmap.look if gmap is not None else None)
        mapped = mapped_paths(region, settings, c["xy"])
        paths = beside_paths(region, settings, c, sec, section_stage.house_drives(work), mapped, sand)
        city = _city_ground(region, settings, c["xy"], paths, _lawns(c, sec), sand)
    if gmap is None and city is not None and city.edges:  # driveways, side streets and yards need no map of the rest
        gmap = grass.GroundMap([])
    if gmap is not None:
        gmap.cuts = cut_batters(dem)
        path_credits = paths_used(region, mapped, c["xy"], work.stage(STAGE))
        if city is not None:
            gmap.paved, gmap.yards = city.paved, city if city.edges else None
    out = work.stage(STAGE)
    found = route_stage.junctions(work, job)
    # Side roads' stubs (`core.stubs`): the road's skirt is held short of them, its verge and skirt cut across their
    # mouths, and its edge lines broken there. Without a plan the road is built exactly as before. Each stub, and its
    # closure, is then checked on the meshes just built (`stubs.faults`, the validator's own checks): one that fails
    # is left out and the road and ground built again without it, so a side road never fails a build.
    plan = section_stage.stubs(work, job)
    # The lines at the traffic signals (`core.signal_lines`): the road is drawn with no centre line between them, nor
    # under a zebra's stripes, nor round a one-lane roundabout.
    line_plan = _signal_line_plan(work, job, found, c, sec)
    zebras = [junctions._station(c["xy"], c["s"], np.asarray(r["xy"], float), float(r["at_m"]))
              for r in route_stage.signs(work, job).get("zebras", []) if r["on"] == "route"]
    marked = signal_lines.rows(line_plan, c["s"]) | signs_core.zebra_rows(zebras, c["s"]) | rb_core.unlined(
        section_stage.roundabouts(work, job), c["s"])
    if zebras and found:
        marked |= zebra_marks.unlined(getattr(region, "rules", AUSTRALIA).crossing, zebras, c["s"], sec["half_left"] + sec["half_right"],
                                      signs_core.ZEBRA_LENGTH_M / 2,
                                      junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"],
                                                       sec["half_right"], stubs=stubs.by_junction(plan)))
    if marked.any():
        sec = {**sec, "lane_marked": marked | sec["lane_marked"] if "lane_marked" in sec else marked}
    # The route's own bridges (`core.bridges`), kept clear of side roads' mouths and roundabouts as planned.
    runs = work.read_json(route_stage.STAGE, "runs.json")
    planned_mouths = _mouths(found, plan, section_stage.roundabouts(work, job), c, sec)
    ramp_plan = section_stage.ramps(work, job)
    if ramp_plan:  # and of the slip ramps' tapers, gores and nose islands (`core.ramps`)
        planned_mouths = ramps_core.with_masks(planned_mouths, ramp_plan, c["s"])
    # On coarse ground a bridge's gap is assumed (`bridges.assumed_gap`), unless a road, railway or path crosses under it.
    crossed_under = (route_stage.crossings(work) + route_stage.crossing_lines(work)
                     + bridges_core.own_crossings(c, np.maximum(sec["half_left"], sec["half_right"])))
    under = bridges_core.under_stations(c, crossed_under)
    # Its piers keep off every road, railway and path crossing under it, drawn or not (`bridges.pier_keep_out`).
    deck_half = np.maximum(sec["half_left"], sec["half_right"]) + bridges_core.KERB_M + bridges_core.PARAPET_W
    of_timber = timber(c, region, settings)
    combined.write(work.stage(STAGE), "bridges", _combined_bridges(c, of_timber, region), region.to_lonlat())
    bridge_plan = bridges_core.plan(c, mouths=planned_mouths, names=[r["tags"].get("name") for r in runs],
                                    under=under, keep_out=bridges_core.pier_keep_out(c, crossed_under, deck_half),
                                    masonry=masonry(c, runs, region),
                                    timber=of_timber)
    decks = bridges_core.Decks(bridge_plan, c, sec, planned_mouths)
    decks = decks if decks else None  # nothing to build: no bridge, and no fill to batter
    # The route's own tunnels (`core.tunnels`): a covered box each, clear of the same mouths; one left an open cutting
    # says why.
    tunnel_plan = tunnels_core.plan(c, mouths=planned_mouths, names=[r["tags"].get("name") for r in runs])
    for t in tunnel_plan:
        if t["left_out"]:
            log.warning(tunnels_core.warning(t))
    tun = tunnels_core.Tunnels(tunnel_plan, c, sec)
    tun = tun if tun else None
    lonlat = region.to_lonlat().transform(c["xy"][::50, 0], c["xy"][::50, 1])
    jurisdiction = police_car.jurisdiction_for(region, list(zip(*lonlat)))
    reverses = tuple(lay.reverse for lay in layouts_for(job.layouts.value))
    # Roads crossing the route (`core.crossing_roads`): the ground under each deck over it is held below its underside.
    crossing = section_stage.crossing_roads(work)
    ground_dem = crossing_roads.GroundUnderDecks(dem, crossing["decks"]) if crossing and crossing["decks"] else dem
    crossed: dict = {}
    # Slip ramps (`core.ramps`): built with the stubs and closed with them, under the same cap on police cars; each
    # checked on the meshes just built as a stub is, and one that fails left out (`ramps_core.settle`).
    ramp_state = {"ramps": ramp_plan, "built": None}
    # Kerbs and footpaths on town stretches (`core.kerbs`), from the section stage's plan.
    kerb = _kerbed(work, job, found, plan, ramp_plan, section_stage.roundabouts(work, job), c, sec)
    # A race track (`core.race`) has none of a country road's furniture; what it has instead is built last.
    place = race_track.venue(work)
    unpainted = (race_track.unpainted(place, c, sec, frame) if place is not None
                 else {side: _no_edges(sec, getattr(region, "rules", AUSTRALIA)) for side in "LR"} if "bare" in sec or "own_lines" in sec else None)

    # A road authority's survey (`core.road_survey`): its sealed shoulders, and further down its barriers.
    survey = section_stage.road_survey(work) if place is None else None
    shoulder = shoulders.widths(c["s"], survey) if survey is not None else None
    post_clear = shoulders.posts(shoulder) if shoulder is not None else None

    # Retaining walls above the road (`core.retaining_walls`), off its own bridges, out of its tunnels and clear of the
    # side roads' mouths.
    walls = None
    if section_stage.retaining_walls(work) and place is None:
        walls = retaining_walls.Walls(section_stage.retaining_walls(work), furniture_mouths(
            planned_mouths, None, decks.parapet if decks and decks.bridges else None, tun.walls if tun else None))

    route_edges = _route_edges(c, sec, kerb) if place is None else None

    def ground_for(stubs_now):
        """The heights to build on, lowered between the route and the roads beside it (`core.between_roads`)."""
        beside = [*(stubs_now or ()), *(ramp_state["ramps"] or ())]
        if route_edges is None or not beside:
            return ground_dem
        return between_roads.Eased(ground_dem, route_edges, [_road_edges(r) for r in beside])

    def build(stubs_now):
        ramps_now = ramp_state["ramps"]
        rb, built, water, ground_meshes = _road_and_ground(stubs_now, c, sec, frame, ground_for(stubs_now), gmap,
                                                           settings, region,
                                                           crossing=crossing, crossed=crossed, decks=decks,
                                                           ramps=ramps_now, ramp_out=ramp_state, kerb=kerb,
                                                           tunnels=tun, unpainted=unpainted,
                                                           verge_climb=race_track.VERGE_RISE if place is not None else None,
                                                           walls=walls, shoulder=shoulder, stays=stays,
                                                           pits=race_track.pits(place) if place is not None else None)
        closed = None
        if stubs_now or ramps_now:
            # Each stub closed off the stage, and police cars at some of the major closures (`core.stub_closures`),
            # standing on the ground just built.
            every = stubs_now + ramps_now
            top = stub_closures.TopSurface(ground_meshes, frame, stub_closures.areas(every))
            closed = stub_closures.place(joins.closed(every), found + ramps_core.junctions_for(ramps_now), c, sec, frame, top,
                                         jurisdiction=jurisdiction, reverses=reverses)
        return rb, built, water, ground_meshes, closed

    found_wrong = {}  # what `all_faults` last looked at, and found

    def all_faults(stubs_now, result, extra=()):
        """`stubs.faults` with the ramps' checks alongside: their closures count as on a stub, their faults theirs.
        The side roads' settling and then the ramps' ask it of the same build, which is looked at once."""
        if found_wrong.get("result") is not result:
            found_wrong.update(result=result, faults=stubs.faults(
                stubs_now, result[3], result[4].meshes if result[4] is not None else [], c, sec, frame,
                extra=list(extra) + ramps_core.checks(ramp_state["ramps"], c, sec, frame)))
        return found_wrong["faults"]

    def check(stubs_now, result):
        return ramps_core.without_ramps(all_faults(stubs_now, result))

    planned = bool(plan)
    rings = section_stage.roundabouts(work, job)
    ring_built, dropped_rings = None, []
    if rings:
        # Roundabouts (`core.roundabouts`): their rings, islands and exits are built and checked with the stubs, and
        # their exits closed with the side roads; a ring that fails is left out whole (`rb_core.settle`).
        def build_rings(state):
            stubs_now, rings_now = state
            ramps_now = ramp_state["ramps"]
            rb, pair, water, ground_meshes = _road_and_ground(stubs_now, c, sec, frame, ground_for(stubs_now), gmap, settings,
                                                              region, rings=rings_now, crossing=crossing,
                                                              crossed=crossed, decks=decks, ramps=ramps_now,
                                                              ramp_out=ramp_state, kerb=kerb, tunnels=tun,
                                                              unpainted=unpainted, walls=walls,
                                                              shoulder=shoulder, stays=stays)
            closed = None
            every = stubs_now + rb_core.exit_stubs(rings_now) + ramps_now
            if every:
                top = stub_closures.TopSurface(ground_meshes, frame, stub_closures.areas(every))
                closed = stub_closures.place(joins.closed(every), found + rb_core.exit_junctions(rings_now)
                                             + ramps_core.junctions_for(ramps_now), c, sec, frame, top,
                                             jurisdiction=jurisdiction, reverses=reverses,
                                             parents=rb_core.parents(rings_now), extra_road=rb_core.paved(rings_now))
            return rb, pair if isinstance(pair, tuple) else (pair, None), water, ground_meshes, closed

        def check_rings(state, result):
            stubs_now, rings_now = state
            return ramps_core.without_ramps(all_faults(stubs_now, result, rb_core.checks(rings_now, c, sec, frame)))

        def ramp_faults_rings(ramps_now, out):
            return ramps_core.faults_of(all_faults(out[0], out[2], rb_core.checks(out[1], c, sec, frame)),
                                        ramp_state["built"])

        plan, rings, (rb, (built, ring_built), water, meshes, closed), dropped, dropped_rings = ramps_core.settle(
            ramp_state, lambda: rb_core.settle((plan, rings), build_rings, check_rings, STUB_REBUILDS, log),
            ramp_faults_rings, STUB_REBUILDS, log)
    else:
        def ramp_faults(ramps_now, out):
            return ramps_core.faults_of(all_faults(out[0], out[1]), ramp_state["built"])

        plan, (rb, built, water, meshes, closed), dropped = ramps_core.settle(
            ramp_state, lambda: stubs.settle(plan, build, check, STUB_REBUILDS, log), ramp_faults, STUB_REBUILDS, log)
    found_wrong.clear()  # or it would hold on to the meshes
    bridge_faults = bridges_core.faults(decks.records(rb), meshes, frame) if decks and decks.spans else {}

    def rebuild():
        """All of it again for the bridges as they now stand; the stubs and rings as settled."""
        if rings:
            return build_rings((plan, rings))
        rb, built, water, ground_meshes, closed = build(plan)
        return rb, (built, None), water, ground_meshes, closed

    if bridge_faults and decks.tighten(bridge_faults):
        # An open deck the ground stands too near is tried once more with the ground beside it held closer.
        log.info("open decks tried again, the ground beside them held closer: %s", bridge_faults)
        rb, (built, ring_built), water, meshes, closed = rebuild()
        bridge_faults = (bridges_core.faults(decks.records(rb), meshes, frame)
                         | bridges_core.holes_beside(decks, meshes, frame))
    if bridge_faults and decks.shorten(bridge_faults, bridges_core.ground_near(decks.records(rb), meshes, frame)):
        # Then with only the stretch by those places on the ground, the rest of it left open.
        log.info("open decks cut short where the ground stands too near them: %s",
                 {b["id"]: [b["cut_short_from"], b["open_rows"]] for b in decks.bridges if b["id"] in decks.short})
        rb, (built, ring_built), water, meshes, closed = rebuild()
        bridge_faults = (bridges_core.faults(decks.records(rb), meshes, frame)
                         | bridges_core.holes_beside(decks, meshes, frame))
    if bridge_faults:
        # An open deck that still fails its checks is built on the ground, with its parapets.
        log.warning("bridges built on the ground, their open decks failing checks: %s", bridge_faults)
        decks.close(bridge_faults)
        rb, (built, ring_built), water, meshes, closed = rebuild()
    ramps_now, ramp_built = ramp_state["ramps"], ramp_state["built"]
    ramps_core.log_paint(ramp_built, ramps_now, log)  # once, for the ramps as settled
    (out / BRIDGES).unlink(missing_ok=True)
    if decks and decks.bridges:
        work.write_json(STAGE, BRIDGES, {"version": bridges_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                         "bridges": decks.records(rb)})
    (out / TUNNELS).unlink(missing_ok=True)
    if tunnel_plan:
        work.write_json(STAGE, TUNNELS, {"version": tunnels_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                         "tunnels": tun.records() if tun else tunnel_plan})
    (out / STUBS).unlink(missing_ok=True)
    if planned:
        doc = work.read_json(section_stage.STAGE, section_stage.STUBS)
        work.write_json(STAGE, STUBS, {**doc, "stubs": plan,
                                       "skipped": sorted(doc["skipped"] + dropped, key=lambda d: d["junction"])})
    (out / RAMPS).unlink(missing_ok=True)
    if ramp_plan:
        doc = work.read_json(section_stage.STAGE, section_stage.RAMPS)
        work.write_json(STAGE, RAMPS, {**doc, "ramps": ramps_now,
                                       "skipped": sorted(doc["skipped"] + ramp_state.get("dropped", []),
                                                         key=lambda d: d["junction"])})
    (out / ROUNDABOUTS).unlink(missing_ok=True)
    if section_stage.roundabouts(work, job):
        doc = work.read_json(section_stage.STAGE, section_stage.ROUNDABOUTS)
        work.write_json(STAGE, ROUNDABOUTS, {**doc, "roundabouts": rings, "skipped": doc["skipped"] + dropped_rings})
    # Side roads' mouths (`core.junctions`): no guard rail, guide post, curve marker or sign stands in one; nor on a
    # roundabout's island side, between its ends (`rb_core.masks`).
    road_mouths = junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                   stubs=stubs.by_junction(plan)) if found else []
    mouths = junctions.masks(road_mouths, c["s"]) if found else None
    if rings:
        ring_masks = rb_core.masks(rings, c["s"])
        mouths = ring_masks if mouths is None else {k: mouths[k] | ring_masks[k] for k in "LR"}
    if ramps_now:  # nor along a slip ramp's taper, gore and nose island (`ramps_core.masks`)
        ramp_masks = ramps_core.masks(ramps_now, c["s"])
        mouths = ramp_masks if mouths is None else {k: mouths[k] | ramp_masks[k] for k in "LR"}
    # Nor in a driveway's, a service road's, a track's or a private road's mouth (`junctions.find_driveways`), except
    # on the route's own bridges, where nothing meets the road at its level.
    drive = junctions.mouths(route_stage.driveways(work, job), c["s"], c["xy"], c["heading"], sec["half_left"],
                             sec["half_right"])
    drive_masks = junctions.masks(drive, c["s"]) if drive else None
    junction_stats = {"found": len(found)} if found else None
    if ramp_plan:
        junction_stats = junction_stats or {}
        junction_stats["ramps"] = ramp_built.stats if ramp_built is not None and ramps_now else {"ramps": 0}
        if ramp_state.get("dropped"):
            junction_stats["ramps_left_out"] = len({d["junction"] for d in ramp_state["dropped"]})
    if rings:
        junction_stats = junction_stats or {}
        junction_stats["roundabouts"] = ring_built.stats if ring_built is not None else {"rings": 0}
    if built is not None:
        junction_stats["stubs"] = built.stats
    if dropped:
        junction_stats["stubs_left_out"] = len({d["junction"] for d in dropped})
    # The speed signs and the CAMs' limit: a State road's own speed zones where they cover, else OSM's `maxspeed`.
    limits, limits_back, speed_summary, speed_credits = (speed_limits(region, settings, c, runs, out) if place is None
                                                         else (None, None, None, []))
    (out / ROAD_GUIDE).unlink(missing_ok=True)
    guide = _road_guide(region, settings, c, runs, limits, limits_back, speed_credits) if place is None else None
    if guide is not None:
        work.write_json(STAGE, ROAD_GUIDE, guide)
    # The speed humps, raised tables and cushions (`core.speed_humps`), on the road as settled above: before whatever is
    # painted on the road or stands on it, which goes by its highest surface.
    crossings_at = [junctions._station(c["xy"], c["s"], np.asarray(r["xy"], float), float(r["at_m"]))
                    for r in route_stage.pedestrian_crossings(work, job)]
    humps, hump_signs = _speed_humps(work, job, c, sec, rb, runs, frame, limits, rings, crossings_at) if place is None \
        else (speed_humps.Built(), [])
    meshes += humps.meshes
    (out / SPEED_HUMPS).unlink(missing_ok=True)
    if humps.records:
        work.write_json(STAGE, SPEED_HUMPS, {"version": speed_humps.FORMAT_VERSION, **humps.stats, "drawn": humps.records})
    # The level crossings (`core.railways`): no guard rail, guide post, light or sign but their own between the lines
    # where traffic holds.
    crossing_plan, draw_crossings = railways.Plan(), None
    if place is None and route_stage.rail_lines(work) is not None:
        crossing_plan, draw_crossings = _level_crossings(
            work, c, sec, frame, runs, meshes, limits,
            furniture_mouths(mouths, drive_masks, decks.parapet if decks and decks.bridges else None,
                             tun.walls if tun else None), kerb, post_clear, getattr(region, "rules", AUSTRALIA).signs)
    rails, rail_stats = [], {"skipped": "DEM too coarse to place rails"}
    fine = c["fine"] if "fine" in c else np.full(len(c["s"]), getattr(dem, "resolution_m", 2.0) <= FINE_DEM_M)
    if place is not None:  # its barriers are its own item's, but for a bridge's rails
        fine, rail_stats = np.zeros(len(c["s"]), dtype=bool), {"skipped": "race track"}
    no_rail = np.zeros(len(c["s"]), dtype=bool)
    masks = {"L": no_rail, "R": no_rail}
    if fine.any():  # only where the DEM shows real drops: a coarse one shows hillsides as cliffs
        masks = roadside.rail_masks(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                                    sec["slope_left"], sec["slope_right"], dem.sample, allowed=fine)
    # A road authority's survey (`core.road_survey`) goes before the ground's slope, wherever it covers, on any DEM.
    rail_kinds, survey_stats = None, None
    if survey is not None:
        masks, rail_kinds, survey_stats = road_survey.rails(c["s"], survey, masks)
    median = no_rail
    if "own_edges" in sec and place is None:  # a motorway's median has a rail where no barrier is mapped (`core.motorways`)
        median = motorways.medians(c["xy"], c["heading"], c["run"], runs, sec["own_edges"]) & ~masks["R"]
        masks = {**masks, "R": masks["R"] | median}
        if rail_kinds is not None:
            rail_kinds = {**rail_kinds, "R": np.where(median, road_survey.CODES[road_survey.RAIL], rail_kinds["R"])}
    # The route's own bridges: rails on both sides wherever the deck stands clear of the ground, on any DEM.
    on_bridge = roadside.bridge_mask(c["s"], c["bridge"], c["z"] - c["z_raw"]) if "bridge" in c else no_rail
    if on_bridge.any():
        masks = {side: mask | on_bridge for side, mask in masks.items()}
    if decks and decks.bridges:  # on the bridge itself the parapet takes over, sharing the rail's end station
        masks = {side: mask & ~bridges_core.interior(decks.parapet[side]) for side, mask in masks.items()}
    if tun:  # and in a tunnel its wall
        masks = {side: mask & ~tun.walls[side] for side, mask in masks.items()}
    driveway_stats = {"found": len(drive)} if drive else None
    if fine.any() or on_bridge.any() or survey is not None or median.any():
        if crossing_plan.masks is not None:
            masks, _ = roadside.clear_mouths(masks, crossing_plan.masks, c["s"])
        if mouths is not None:
            masks, junction_stats["rail_m_removed"] = roadside.clear_mouths(masks, mouths, c["s"])
        if drive_masks is not None:
            before = masks
            masks, driveway_stats["rail_m_removed"] = roadside.clear_mouths(
                masks, {k: drive_masks[k] & ~on_bridge for k in "LR"}, c["s"])
            # The driveways a rail used to run across: a rail now ends either side of each.
            driveway_stats["rail_gaps"] = sum(
                bool((before[m.side] & ~masks[m.side] & (c["s"] >= m.s0) & (c["s"] <= m.s1)).any()) for m in drive)
        behind = kerb.kerbs.rail_offsets() if kerb is not None else None
        if survey is not None:
            fixed = {k: (decks.parapet[k] if decks else no_rail) | (tun.walls[k] if tun else no_rail) for k in "LR"}
            behind = _surveyed_places(survey, masks, behind, c, sec, meshes, frame, fixed, shoulder)
        if "leg_left" in sec:  # nor on the road of another leg of the route beside this one
            behind = _short_of_legs(behind, sec)
        if road_mouths:  # nor on a side road: one behind a footpath stands further out than a mouth is judged at
            reached = junctions.on_side_roads(road_mouths, c["s"], c["xy"], roadside.rail_places(
                c["xy"], c["heading"], sec["half_left"], sec["half_right"], behind), roadside.SIDE_ROAD_CLEAR_M)
            masks, more = roadside.clear_mouths(masks, {k: reached[k] & ~on_bridge for k in "LR"}, c["s"])
            junction_stats["rail_m_removed"] = {k: round(v + more[k], 1)
                                                for k, v in junction_stats["rail_m_removed"].items()}
        rails, rail_stats = roadside.guard_rails(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"],
                                                 sec["half_right"], sec["slope_left"], sec["slope_right"],
                                                 dem.sample, frame, allowed=fine, masks=masks,
                                                 behind=behind, kinds=rail_kinds)
        if survey_stats is not None:
            rail_stats["survey"] = survey_stats
        if survey is not None and any(survey.traced[k].any() for k in "LR"):
            combined.write(out, "safety_barriers", _combined_barriers(work, region, c, sec, masks, survey.traced, rail_kinds,
                                                                      behind, on_bridge), region.to_lonlat())
        if on_bridge.any():
            rail_stats["on_bridges_m"] = round(float(on_bridge.sum() * (c["s"][1] - c["s"][0])), 1)
    meshes += rails
    (out / SPEED_LIMITS).unlink(missing_ok=True)
    if speed_summary is not None:
        work.write_json(STAGE, SPEED_LIMITS, speed_summary)
    # Nothing stands on a bridge but its parapets and their reflectors: no guide post, curve marker or sign, as in a
    # side road's mouth (a post due there goes up just past it, a sign moves off it).
    # Nor in a driveway's mouth.
    # Nor in a tunnel's box, between its walls.
    furn_mouths = furniture_mouths(mouths, drive_masks, decks.parapet if decks and decks.bridges else None,
                                   tun.walls if tun else None, crossing_plan.masks)
    ramp_zone = pram_core.zone(kerb.pram if kerb is not None else None, c["s"], c["xy"], c["heading"],
                               sec["half_left"], sec["half_right"], plan)
    floodways = _floodways(work, c)
    rules = getattr(region, "rules", AUSTRALIA)
    posted, posted_stats, posted_credits = (_posted_signs(region, settings, c, found, limits, limits_back,
                                                           runs)
                                            if place is None else (None, None, []))
    furn, furn_stats, atlas = ([], {"skipped": "race track"}, None) if place is not None else furniture.furniture(
        c["s"], c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
        sec["slope_left"], sec["slope_right"], sec["superelevation"], limits, frame, masks["L"], masks["R"],
        unsealed=sec["unsealed"] if "unsealed" in sec else None,
        mouth_l=furn_mouths["L"] if furn_mouths is not None else None,
        mouth_r=furn_mouths["R"] if furn_mouths is not None else None,
        **_no_cams(rings, c, sec, rules), no_posts=_no_posts(c, runs, rules),
        kerbs=kerb.kerbs if kerb is not None else None, limits_reverse=_limits_back(sec, limits_back), shoulder=shoulder,
        unlimited=furniture.no_limit(c["run"], runs) if rules.no_limit else None,
        ramps=ramp_zone, rules=rules, ground=_TopNear(meshes, frame, ("1GRASS",)),
        **({"floodways": floodways} if floodways else {}), **({"posted": posted} if posted is not None else {}),
        **({"legs": {"L": sec["leg_left"], "R": sec["leg_right"]}} if "leg_left" in sec else {}),
        **({"humps": hump_signs} if hump_signs else {}))
    speed_posts, boards_at = furn_stats.pop("sign_posts", []), furn_stats.pop("boards", [])
    if posted_stats is not None:
        furn_stats["posted_signs"] = posted_stats
    if posted is not None:
        made_up = furn_stats.pop("made_up_speed_signs")
        posted_stats["made_up"] = len(made_up)
        combined.write(out, "speed_signs", _combined_signs(region, c, posted[0], made_up, speed_credits),
                       region.to_lonlat())
    if decks and decks.bridges and atlas is not None:
        furn += bridges_core.reflectors(decks, rb, frame, atlas)
    meshes += furn
    textures = {}
    if furn:
        textures[furniture.MATERIAL] = str(out / "furniture.png")
        keep_right.drawn(region, furniture.MATERIAL, atlas.image, atlas.cells).save(textures[furniture.MATERIAL])
    # Traffic signals and street-name blades (`core.signals`), at the corners of the junctions, clear of the mouths
    # the furniture keeps out of; but a lay-by, a bus lane or another service way running beside the route, whose
    # "mouth" is its whole length, doesn't keep a junction's corner post away (`signals.ALONGSIDE_MOUTH_M`).
    short_drive = [m for m in drive if m.s1 - m.s0 <= signals.ALONGSIDE_MOUTH_M]
    short_drive_masks = junctions.masks(short_drive, c["s"]) if short_drive else None
    post_mouths = furniture_mouths(mouths, short_drive_masks,
                                   decks.parapet if decks and decks.bridges else None, tun.walls if tun else None,
                                   crossing_plan.masks)
    # Nor on a pram ramp or its wings (`core.pram_ramps`): the ramps keep clear of the signals' corners already.
    on_ramps = pram_core.station_masks(kerb.pram if kerb is not None else None, c["s"])
    if on_ramps is not None:
        post_mouths = on_ramps if post_mouths is None else {k: post_mouths[k] | on_ramps[k] for k in "LR"}
    sig = _signals(work, job, found, plan, c, sec, frame, runs, post_mouths, kerb, post_clear, rules.street_names)
    meshes += sig.meshes
    (out / SIGNALS).unlink(missing_ok=True)
    if sig.records:
        work.write_json(STAGE, SIGNALS, {"version": signals.FORMAT_VERSION, "drawn": sig.records})
    if sig.atlas is not None:
        textures[signals.TEXTURE] = str(out / f"{signals.TEXTURE}.png")
        keep_right.drawn(region, signals.TEXTURE, sig.atlas.image, sig.atlas.cells).save(textures[signals.TEXTURE])
    # Regulatory signs and zebra crossings (`core.signs`): GIVE WAY and STOP where OSM tags them, ONE WAY and NO ENTRY
    # from `oneway`, pedestrian crossings' signs and stripes; kept out of the same mouths as the signals' posts.
    # And the signs the road authority records one by one (`core.sign_boards`), which stand instead where it has all.
    # And those with a town's name (`core.town_names`), made up where the authority's list has none.
    recorded = _recorded_signs(region, settings, c) if place is None else None
    names = _town_names(region, settings, c, runs, limits, limits_back, recorded) if place is None else []
    far = (_distance_signs(region, settings, c, sec, runs, found, dem, limits, limits_back, recorded)
           if place is None else [])
    speed_at = [(b.station, b.side) for b in posted[0]] if posted else []
    schools = school_zones.plan(runs, c["run"], c["s"], c["xy"], limits, limits_back, _one_way(c, runs),
                                _beside_route(speed_posts, c),
                                getattr(region, "school_zone_end_signs", None)
                                ) if place is None and rules.australian_signs else []
    exits = route_stage.motorway_exits(work) if place is None and "own_edges" in sec else []
    blue = motorway_signs.plan(exits, c["s"], c["xy"], sec["own_edges"], post_mouths,
                               {"L": sec["half_left"], "R": sec["half_right"]},
                               [f.line for f in mapped_fences(region, settings, c, sec)[0]]) if exits else []
    sgn, real = _signs(work, job, found, plan, c, sec, frame, meshes, dem, drive, post_mouths, sig, kerb,
                       ramp_zone=ramp_zone, clear=post_clear,
                       recorded=recorded, speed=speed_at, oneway=_one_way(c, runs), carriageways=_carriageways(c, runs),
                       names=names + schools + far + blue, standing=speed_posts, yards=getattr(gmap, "yards", None),
                       look=rules.signs, paint=rules.zebra, crossing=rules.crossing, runs=runs, give_way=rules.give_way,
                       no_yield=np.array([str(r["tags"].get("highway")).split("_")[0] in ("motorway", "trunk")
                                          for r in runs], bool)[np.asarray(c["run"], int)])
    meshes += sgn.meshes + real.meshes
    (out / SIGNS).unlink(missing_ok=True)
    if sgn.records:
        work.write_json(STAGE, SIGNS, {"version": signs_core.FORMAT_VERSION, "drawn": sgn.records})
    if sgn.atlas is not None:
        textures[signs_core.TEXTURE] = str(out / f"{signs_core.TEXTURE}.png")
        keep_right.drawn(region, signs_core.TEXTURE, sgn.atlas.image, sgn.atlas.cells).save(textures[signs_core.TEXTURE])
    (out / SIGN_BOARDS).unlink(missing_ok=True)
    if names:
        ids = {q.sign.id for q in names}
        real.stats["made_up_names"] = sum(r["id"] in ids and "e" in r for r in real.records)
    if far:
        ids = {q.sign.id for q in far}
        real.stats["made_up_distances"] = sum(r["id"] in ids and "e" in r for r in real.records)
    if blue:
        ids = {q.sign.id for q in blue}
        real.stats["motorway_signs"] = sum(r["id"] in ids and "e" in r for r in real.records)
    if schools:
        real.stats["school_zones"] = sum(_at_school(r) and "e" in r for r in real.records)
    if real.records:
        work.write_json(STAGE, SIGN_BOARDS, {"version": sign_boards.FORMAT_VERSION, **real.stats, "drawn": real.records})
        combined.write(out, "road_signs", _combined_boards(region, sgn.records, real.records, recorded),
                       region.to_lonlat())
    if real.atlas is not None:
        textures[sign_boards.TEXTURE] = str(out / f"{sign_boards.TEXTURE}.png")
        keep_right.drawn(region, sign_boards.TEXTURE, real.atlas.image, real.atlas.cells).save(textures[sign_boards.TEXTURE])
        posted_credits += [a for a in (region.posted_signs_attributions[k] for k in sorted(
            {r.source for r in (recorded.signs if recorded is not None else ())})) if a not in posted_credits]
        posted_credits += [OSM_PLACES] * bool(real.stats.get("made_up_names") or real.stats.get("made_up_distances"))
    # Parking bays, yellow lines and parking signs (`core.parking`), on the road as built and on the footpaths, clear of
    # every post standing.
    standing = ([(e, n) for e, n, _ in sig.posts]
                + [(r["e"], r["n"]) for r in sgn.records + real.records if "e" in r] + speed_posts)
    park = _parking(work, c, sec, frame, rb, runs, kerb, found, plan, post_mouths, standing,
                    [(r["e"], r["n"]) for r in sgn.records if "e" in r and r["kind"] in signs_core.BAN_KINDS])
    meshes += park.meshes
    (out / PARKING).unlink(missing_ok=True)
    if park.meshes:
        work.write_json(STAGE, PARKING, {"version": parking_core.FORMAT_VERSION, **park.stats, "drawn": park.records})
        textures[parking_core.TEXTURE] = str(out / f"{parking_core.TEXTURE}.png")
        park.atlas.image.save(textures[parking_core.TEXTURE])
    # Bus stops, their shelters and benches (`core.bus_stops`), clear of the same mouths and every post standing.
    standing += [(r["e"], r["n"]) for r in park.records if "e" in r]
    bus = _bus_stops(work, job, c, sec, frame, meshes, dem, post_mouths, masks, kerb, standing, post_clear, rules.bus_words)
    meshes += bus.meshes
    (out / BUS_STOPS).unlink(missing_ok=True)
    if bus.records:
        work.write_json(STAGE, BUS_STOPS, {"version": bus_core.FORMAT_VERSION, **bus.stats, "drawn": bus.records})
    if bus.atlas is not None:
        textures[bus_core.TEXTURE] = str(out / f"{bus_core.TEXTURE}.png")
        keep_right.drawn(region, bus_core.TEXTURE, bus.atlas.image, bus.atlas.cells).save(textures[bus_core.TEXTURE])
    # Lane arrows (`core.lane_marks`) where OSM maps the lanes one by one, and the lines of three lanes or more.
    (out / LANES).unlink(missing_ok=True)
    in_mouth = mouths["L"] | mouths["R"] if mouths is not None else np.zeros(len(c["s"]), bool)
    on_ring = rb_core.cam_mask(rings, c["s"]) if rings else None
    if rings:
        in_mouth = in_mouth | on_ring
    if line_plan:  # at the signals the lanes run up to the lines, not only to the mouth
        own = {rec["node"] for rec in line_plan}
        others = _mouths([j for j in found if j["node"] not in own], plan, rings, c, sec)
        others = others["L"] | others["R"] if others is not None else np.zeros(len(c["s"]), bool)
        if ramps_now:
            ramp_masks = ramps_core.masks(ramps_now, c["s"])
            others = others | ramp_masks["L"] | ramp_masks["R"]
        if rings:
            others = others | on_ring
        in_mouth = signal_lines.lane_ends(line_plan, c["s"], in_mouth, others)
    no_lines = on_ring  # nor between the lines at a set of signals
    if line_plan:
        at_signals = signal_lines.rows(line_plan, c["s"])
        no_lines = at_signals if on_ring is None else on_ring | at_signals
    lane_paint = lane_marks.build(
        section_stage.lanes(work), rb, c["s"], frame, blocked=in_mouth, ring=no_lines,
        zones=section_stage.kerb_use(work),
        crossings=crossings_at + [r["station_m"] for r in humps.records if "station_m" in r],
        middle_paint=centre_lines.material(getattr(region, "rules", AUSTRALIA).centre),
        twin_m=_twin_m(getattr(region, "rules", AUSTRALIA).centre), aside=sec["aside_left"] if "aside_left" in sec else None,
        edges_off=_either(mouths, drive_masks))
    meshes += lane_paint.meshes
    centre_paint = _centre_lines(work, region, c, sec, runs, rb, frame, no_lines, in_mouth, limits, kerb, mouths)
    meshes += centre_paint.meshes
    if lane_paint.records:
        work.write_json(STAGE, LANES, {"version": lane_marks.FORMAT_VERSION, **lane_paint.stats,
                                       "drawn": lane_paint.records})
    # The stop lines and pedestrian crossing lines at the signals (`core.signal_lines`).
    sig_lines = _signal_lines(work, job, line_plan, found, plan, c, sec, rb, frame, meshes, lane_paint.dividers)
    meshes += sig_lines.meshes
    (out / SIGNAL_LINES).unlink(missing_ok=True)
    if sig_lines.records:
        work.write_json(STAGE, SIGNAL_LINES, {"version": signal_lines.FORMAT_VERSION, **sig_lines.stats,
                                              "drawn": sig_lines.records})
    # The give way and stop lines elsewhere: at roundabouts, and where a sign is mapped (`core.hold_lines`).
    held = _hold_lines(work, job, found, plan, rings, c, sec, rb, frame, meshes, runs,
                       getattr(region, "rules", AUSTRALIA).give_way)
    meshes += held.meshes
    (out / HOLD_LINES).unlink(missing_ok=True)
    if held.records:
        work.write_json(STAGE, HOLD_LINES, {"version": hold_lines.FORMAT_VERSION, **held.stats, "drawn": held.records})
    if lane_paint.meshes or sig_lines.meshes or held.meshes or centre_paint.meshes:
        textures[lane_marks.TEXTURE] = str(out / f"{lane_marks.TEXTURE}.png")
        lane_marks.texture().save(textures[lane_marks.TEXTURE])
    if any(m.material == lane_marks.YELLOW for m in lane_paint.meshes + centre_paint.meshes):
        textures[lane_marks.YELLOW] = str(out / f"{lane_marks.YELLOW}.png")
        lane_marks.texture(paint=lane_marks.PAINT_YELLOW).save(textures[lane_marks.YELLOW])
    if any(m.material == speed_humps.PAINT_MATERIAL for m in humps.meshes):
        textures[speed_humps.PAINT_MATERIAL] = str(out / f"{speed_humps.PAINT_MATERIAL}.png")
        speed_humps.texture().save(textures[speed_humps.PAINT_MATERIAL])
    # The poles and overhead wires along the tram tracks (`core.tram_wires`, the section stage's plan).
    wired = tram_wires.build(section_stage.tram_poles(work), frame,
                             _TopNear(meshes, frame, (*stub_closures.GROUND_PREFIXES, *PAVED)))
    meshes += wired.meshes
    for name, image in wired.textures().items():
        textures[name] = str(out / f"{name}.png")
        image.save(textures[name])
    # Where a street light's column may stand (`core.street_lights`): the track stage puts them up, last, once the trees
    # and everything else beside the road are known.
    (out / STREET_LIGHTS).unlink(missing_ok=True)
    crossed_kerb = {side: kerb.x[side] > 0 for side in "LR"} if kerb is not None else None
    light_mouths = furniture_mouths(post_mouths, crossed_kerb)
    if rings:
        light_mouths = up_to_mouths_on_arcs(
            light_mouths, found, plan, rings, c, sec, ramps_core.masks(ramps_now, c["s"]) if ramps_now else None,
            short_drive_masks, decks.parapet if decks and decks.bridges else None, tun.walls if tun else None, on_ramps,
            crossed_kerb, crossing_plan.masks)
    light_plan = lights_core.plan(c["s"], c["run"], [r["tags"] for r in runs], sec["half_left"], sec["half_right"],
                                  kerb.kerbs.k if kerb is not None else None, rails=masks,
                                  blocked=light_mouths, wide=lights_core.runs_wide(
                                      c["s"], c["curvature"], sec["superelevation"], np.fmax(limits, limits_back),
                                      [("R" if r["island_side"] == "left" else "L", *map(int, r["mouth"]["rows"]))
                                       for r in rings or []])) if place is None else None
    columns, light_credits = street_light_columns(region, settings, c) if place is None else ((), [])
    if len(columns):
        light_plan = lights_core.with_columns(light_plan, c["s"], c["xy"], c["heading"], sec["half_left"],
                                              sec["half_right"], columns)
    if light_plan is None or not len(light_plan.columns):
        light_credits = []
    if place is None:
        light_plan, light_credits = with_traced_lights(light_plan, light_credits, traced_lights(region, settings, c), c, sec,
                                                       region, out)
    if light_plan is not None:
        np.savez_compressed(out / STREET_LIGHTS, **light_plan.arrays())
    if not job.circuit:  # a circuit's road has no ends to wall off
        walls_at = joined.joined_ends if joined is not None else (False, False)
        ends = roadside.end_walls(c["s"], c["xy"], c["z"], c["heading"], dem.sample, frame,
                                  sec["half_left"], sec["half_right"])
        shut = {f"1WALL_END_{end}" for end, open_end in zip(("START", "FINISH"), walls_at) if not open_end}
        meshes += [w for w in ends if w.name in shut]
    # Railways and paths crossing the route (`core.rail_and_paths`), on the ground and road built above.
    # Then the railway lines themselves, and what stands at the level crossings (`core.railways`).
    has_rail = route_stage.rail_lines(work) is not None
    from mapcreator.pipeline import scenery_stage  # which imports this module

    def solid_ok(xy):
        return scenery_stage._clear_of_spawns(xy, np.zeros(len(xy)), job, c, sec)

    lines_built, off_lines = _rail_and_paths(work, c, sec, frame, dem, meshes, rb, built, crossed.get("built"),
                                             extra=crossed.get("footprint"), ramps=ramps_now, lines=not has_rail,
                                             solid_ok=solid_ok)
    rail_meshes, line_stats = _railways(work, c, sec, frame, meshes, off_lines, lines_built.banks)
    level = draw_crossings() if draw_crossings is not None else railways.Built([], None, {})
    rail_wired = _rail_wires(work, region, settings, c, sec, frame, meshes, rail_meshes, off_lines, lines_built.decks)
    (out / f"{platforms.CONCRETE}.png").unlink(missing_ok=True)
    stations = _platforms(dem, region, settings, c, frame, meshes, rail_meshes)
    meshes += lines_built.meshes + rail_meshes + level.meshes + rail_wired.meshes + stations.meshes
    for name, image in (*rail_wired.textures().items(), *stations.textures.items()):
        textures[name] = str(out / f"{name}.png")
        image.save(textures[name])
    (out / RAILWAYS).unlink(missing_ok=True)
    if rail_meshes or level.records:
        work.write_json(STAGE, RAILWAYS, {"version": railways.FORMAT_VERSION, "lines": line_stats, **level.stats,
                                          "drawn": level.records})
    if level.atlas is not None:
        textures[railways.TEXTURE] = str(out / f"{railways.TEXTURE}.png")
        keep_right.drawn(region, railways.TEXTURE, level.atlas.image, level.atlas.cells).save(textures[railways.TEXTURE])
    # The closures placed and checked above, last, as before.
    (out / CLOSURES).unlink(missing_ok=True)
    if closed is not None:
        meshes += closed.meshes
        for name, image in closed.textures.items():
            textures[name] = str(out / f"{name}.png")
            _closure_picture(region, name, image).save(textures[name])
        work.write_json(STAGE, CLOSURES, {"version": 1, "closures": closed.records})
        junction_stats["closures"] = closed.stats

    # Gates and cattle grids on the route, open, and water in the fords' dips (`core.gates`).
    (out / GATES).unlink(missing_ok=True)
    gated, ford_water, dry_fords = None, [], 0
    found_gates = route_stage.gates(work)
    if found_gates and found_gates.get("gates"):
        blocked = np.zeros(len(c["s"]), bool)
        for key in ("bridge", "tunnel"):
            blocked |= np.asarray(c[key], bool) if key in c else False
        if furn_mouths is not None:
            blocked |= furn_mouths["L"] | furn_mouths["R"]
        boxes = [(float(g["xy"][0]) - 30.0, float(g["xy"][1]) - 30.0, float(g["xy"][0]) + 30.0,
                  float(g["xy"][1]) + 30.0) for g in found_gates["gates"]]
        gated = gates_core.place(found_gates, c, sec, frame, stub_closures.TopSurface(meshes, frame, boxes),
                                 blocked=blocked)
        meshes += gated.meshes
        for name, image in gated.textures.items():
            textures[name] = str(out / f"{name}.png")
            image.save(textures[name])
        work.write_json(STAGE, GATES, {"version": gates_core.FORMAT_VERSION, **gated.stats, "drawn": gated.records})
    fords_file = work.root / profile_stage.STAGE / gates_core.FORDS_FILE
    if fords_file.exists():
        fords = work.read_json(profile_stage.STAGE, gates_core.FORDS_FILE)["fords"]
        wet = [f for f in fords if "level" in f and "left_out" not in f]
        if gmap is not None:  # `fords` are the route stage's, in its order
            tagged = {id(f): r for f, r in zip(fords, found_gates["fords"])}
            sealed = ~np.asarray(sec["unsealed"], bool) if "unsealed" in sec else np.ones(len(c["s"]), bool)
            dry_fords = len(wet)
            wet = [f for f in wet if not gates_core.runs_dry(
                tagged.get(id(f), f), gmap.look, sealed[np.argmin(np.abs(c["s"] - (f["from_s"] + f["to_s"]) / 2))])]
            dry_fords -= len(wet)
        if wet:
            boxes = []
            for f in wet:  # the ground round each ford, out past the water's reach
                near = (c["s"] >= f["from_s"] - 30.0) & (c["s"] <= f["to_s"] + 30.0)
                pts = np.asarray(c["xy"])[near]
                boxes.append((float(pts[:, 0].min()) - 20.0, float(pts[:, 1].min()) - 20.0,
                              float(pts[:, 0].max()) + 20.0, float(pts[:, 1].max()) + 20.0))
            ford_water = gates_core.water_meshes(wet, c, sec, frame,
                                                 ground=stub_closures.TopSurface(meshes, frame, boxes))
        meshes += ford_water
    # The wear on the sealed road (`core.road_wear`); a race track has its rubber instead (`core.race.rubber`).
    (out / ROAD_WEAR).unlink(missing_ok=True)
    worn = road_wear.Built()
    if place is None:
        worn = _road_wear(
            work, job, c, sec, rb, frame, runs, limits, limits_back, rings=rings,
            humps=[r["station_m"] for r in humps.records if "station_m" in r],
            grids=[r["s"] for r in gated.records if r["kind"] == "cattle_grid" and "left_out" not in r]
            if gated is not None else (), crossings=crossing_plan.masks, decks=decks, tun=tun)
        meshes += worn.meshes
        if worn.meshes:
            work.write_json(STAGE, ROAD_WEAR, {"version": road_wear.FORMAT_VERSION, **worn.stats})

    # Fences between the road and the paddocks beside it (`core.fences`), clear of everything that meets the road.
    (out / FENCES).unlink(missing_ok=True)
    (out / MAPPED_FENCES).unlink(missing_ok=True)
    (out / FIELD_EDGES).unlink(missing_ok=True)
    no_fence = np.zeros(len(c["s"]), bool)
    for key in ("bridge", "tunnel"):
        no_fence |= np.asarray(c[key], bool) if key in c else False
    off_ground = no_fence.copy()
    if place is not None:
        no_fence[:] = True
    if kerb is not None:  # a town
        no_fence |= (np.asarray(kerb.kerbs.k["L"]) > 0) | (np.asarray(kerb.kerbs.k["R"]) > 0)
    if fords_file.exists():
        for f in fords:
            if "left_out" not in f:
                clear_m = gates_core.FORD_SHOULDER_M + gates_core.WATER_OUT_M
                no_fence |= (c["s"] >= f["from_s"] - clear_m) & (c["s"] <= f["to_s"] + clear_m)
    side_mouths = junctions.mouths(found, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                   stubs=stubs.by_junction(plan)) if found else []
    crossing_now = crossing if crossing and (crossing["roads"] or crossing["decks"]) else None
    streets_beside = gmap.yards.streets + gmap.yards.bare if getattr(gmap, "yards", None) is not None else []
    streets_beside = shapely.union_all(streets_beside) if streets_beside else None
    not_here = [
        junctions.zone(side_mouths, c["s"], c["xy"], fences_core.ROAD_CLEAR_M),
        junctions.zone(drive, c["s"], c["xy"], fences_core.DRIVE_CLEAR_M),
        rb_core.zone(rings, fences_core.ROAD_CLEAR_M), ramps_core.zone(ramps_now, fences_core.ROAD_CLEAR_M),
        crossing_roads.zone(crossing_now, fences_core.ROAD_CLEAR_M),
        railways.zone(route_stage.rail_lines(work), fences_core.DRIVE_CLEAR_M),
        bus_core.drawn_zone(bus.records, section_stage.verge_road(c, sec, kerb.kerbs if kerb is not None else None),
                            fences_core.SHELTER_CLEAR_M)]
    # The mapped ones first (`core.mapped_fences`): no paddock fence is made up beside one. A race track has its own.
    mapped, wires = mapped_core.Built(), []
    if place is None:
        mapped, wires = _mapped_fences(
            region, settings, c, sec, kerb.kerbs if kerb is not None else None, frame, jurisdiction, meshes,
            blocked=off_ground, yards=section_stage.yard_fences(work), gmap=gmap, signs=boards_at, zones=[*not_here, ramp_zone] + [w.polygon for w in water] + (
                [streets_beside.buffer(mapped_core.CUT_M)] if streets_beside is not None else []))
    fence_lines = mapped.lines + [w.xy for w in wires]
    if mapped.fields:
        work.write_json(STAGE, FIELD_EDGES, {"version": field_edges.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                             "lines": mapped.fields})
    fenced, fence_credits = _fences(
        region, settings, c, sec, frame, gmap, meshes, water, blocked=no_fence, mapped=wires,
        drives=[m.junction for m in drive] if place is None else [],
        zones=not_here + ([streets_beside.buffer(fences_core.DRIVE_CLEAR_M)] if streets_beside is not None else []) + (
            [shapely.MultiLineString(fence_lines).buffer(mapped_core.INSTEAD_M)] if fence_lines else []))
    (out / f"{street_items.TEXTURE}.png").unlink(missing_ok=True)
    items = street_items.Built()
    if place is None:
        items = _street_items(region, settings, c, sec, kerb.kerbs if kerb is not None else None, frame, meshes, off_ground,
                              [*not_here, ramp_zone, _well_inside(streets_beside)])
    for name, image in items.textures.items():
        textures[name] = str(out / f"{name}.png")
        image.save(textures[name])
    # The letterboxes, on the same ground (`core.letterboxes`).
    boxes = letterboxes.build(letterboxes.off(section_stage.letterboxes(work), _well_inside(streets_beside)), frame,
                              _TopNear(meshes, frame, ("1GRASS",)))
    for name, image in boxes.textures.items():
        textures[name] = str(out / f"{name}.png")
        image.save(textures[name])
    meshes += mapped.meshes + fenced.meshes + boxes.meshes + items.meshes
    if fence_lines:
        parcel_credits, fence_credits = fence_credits, [*fence_credits, OSM_BARRIERS]
        work.write_json(STAGE, MAPPED_FENCES, {"version": mapped_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                               **mapped.stats, "lines": mapped.lines, "looks": mapped.looks})
        combined.write(out, "fences", [
            *(combined.Item(shapely.LineString(line), (OSM_BARRIERS,), {"kind": look})
              for line, look in zip(mapped.lines, mapped.looks)),
            *(combined.Item(shapely.LineString(f["line"]), parcel_credits if f["side"] else (OSM_BARRIERS,),
                            {"kind": mapped_core.WIRE})
              for f in fenced.records if len(f["line"]) > 1)], region.to_lonlat())
    for name, image in mapped.textures.items():
        textures[name] = str(out / f"{name}.png")
        image.save(textures[name])
    for name, image in fenced.textures.items():
        textures[name] = str(out / f"{name}.png")
        image.save(textures[name])
    work.write_json(STAGE, FENCES, {"version": fences_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                    **fenced.stats, "fences": fenced.records, "gates": fenced.gates})

    # Tape and a sign across each side track's mouth (`stub_closures.place_tracks`): a stage closes them off too, but
    # where a shut gate does.
    (out / TRACK_CLOSURES).unlink(missing_ok=True)
    side_tracks = [d for d in route_stage.driveways(work, job) if d.get("kind") in stub_closures.TRACK_KINDS]
    taped = None
    if side_tracks:
        top = stub_closures.TopSurface(meshes, frame, stub_closures.areas([{"outline": d["line"]} for d in side_tracks],
                                                                           margin=15.0))
        on_bridge = np.zeros(len(c["s"]), bool)
        for key in ("bridge", "tunnel"):  # nothing meets the road at its level there
            on_bridge |= np.asarray(c[key], bool) if key in c else False
        taped = stub_closures.place_tracks(side_tracks, c, sec, frame, top, gated=farm_gates.shut_ways(fenced.gates),
                                           skip=lambda d: bool(on_bridge[int(np.argmin(np.abs(c["s"] - d["at_m"])))]))
        meshes += taped.meshes
        for name, image in taped.textures.items():
            textures[name] = str(out / f"{name}.png")
            _closure_picture(region, name, image).save(textures[name])
        work.write_json(STAGE, TRACK_CLOSURES, {"version": 1, "tracks": taped.records})
        junction_stats = (junction_stats or {}) | {"track_closures": taped.stats}

    # The far ends of the roads under the route's bridges fade into the ground (`crossing_roads.fade_meshes`).
    fades, fade_materials = crossing_roads.fade_meshes(crossed.get("built"), frame)
    meshes += fades
    # The bridges over the route (`core.crossing_roads`), and the roads crossing it as drawn.
    deck_meshes, deck_stats = crossing_roads.decks(crossing, frame, ground_dem.sample,
                                                    _TopNear(meshes, frame, ("1GRASS",)))
    meshes += deck_meshes
    (out / CROSSING_ROADS).unlink(missing_ok=True)
    cross_stats = None
    if crossing:
        cross_built = crossed.get("built")
        drawn = crossing_roads.as_built(crossing, cross_built) if cross_built is not None else {
            **crossing, "roads": [], "left_out": []}
        work.write_json(STAGE, CROSSING_ROADS, drawn)
        cross_stats = {**crossing_roads.summary(drawn), "decks": deck_stats,
                       "roads_built": cross_built.stats if cross_built is not None else {"pieces": 0}}

    # Kerbs and footpaths as built (`core.kerbs`): their crossings at driveways, and the returns at side roads.
    (out / KERBS).unlink(missing_ok=True)
    kerb_stats = None
    if not rules.channels:
        meshes = kerbs_core.without_channels(meshes)
    if kerb is not None:
        returns = built.stats.get("kerb_returns", 0) if built is not None else 0
        kerb_stats = {**kerb.stats, "returns": returns,
                      "posts_on_footpath": len(kerb.kerbs.placed)}
        if kerb.pram is not None:  # the pram ramps (`core.pram_ramps`) as drawn, and their TGSIs
            kerb_stats["pram_ramps"] = {
                "route": len(kerb.pram.get("route", [])),
                "returns": built.stats.get("pram_ramps_on_returns", 0) if built is not None else 0,
                "tgsi_meshes": sum(m.name.startswith(kerbs_core.TGSI) for m in meshes),
                "tgsi_m2": round(_area(m for m in meshes if m.name.startswith(kerbs_core.TGSI)), 1)}
        work.write_json(STAGE, KERBS, {"version": kerbs_core.FORMAT_VERSION, **kerb_stats,
                                       "crossings": kerb.records,
                                       **({"ramps": kerb.pram["route"]} if kerb.pram is not None else {})})
    # A race track's own look, then what stands on and beside it (`core.race`), on everything built above.
    (out / race_track.RECORDS).unlink(missing_ok=True)
    race_materials, race_stats = {}, None
    if place is not None:
        mesh.race_road(meshes)
        ctx, meshes = race_track.cut_patches(place, c, sec, frame, meshes, dem.sample)
        meshes = race_track.split_bypass(place, ctx, meshes)
        for item in race_track.build(place, ctx, work, STAGE):
            meshes += item.meshes
            race_materials |= item.materials
            for name, image in item.textures.items():
                textures[name] = str(out / f"{name}.png")
                keep_right.words(region, image, item.words.get(name, ())).save(textures[name])
        race_stats = {k: len(v) for k, v in work.read_json(STAGE, race_track.RECORDS)["records"].items()}
    if gmap is not None and gmap.paved is not None:
        yards = gmap.yards
        if yards is not None:
            meshes = paved_core.strips(meshes, frame, yards.on_court, grass.COURT, yards.courts)
            meshes = paved_core.strips(meshes, frame, yards.on_street, grass.STREET, yards.streets, verges=True)
            meshes = paved_core.strips(meshes, frame, yards.on_bare, grass.GRAVEL, yards.bare, verges=True)
        meshes = paved_core.strips(meshes, frame, gmap.paved, edges=yards.forecourts if yards is not None else ())
        if yards is not None:
            meshes = paved_core.strips(meshes, frame, yards.on_oval, grass.OVAL, yards.ovals)
            meshes = paved_core.strips(meshes, frame, yards.on_sand, grass.SAND, yards.sand)
    if gmap is not None:  # what's left of the grass at a kerb is straw where the ground behind it is
        meshes = paved_core.strips(meshes, frame, paved_core.cured(gmap), grass.PASTURE_DRY)
    # The steep cuttings beside the road made solid (`core.banks`), on all the ground and road as built. Not a race
    # track's: its barriers and run-offs say what stops a car there.
    bank_stats = None
    if place is None:
        paved = [np.asarray(m.positions, float)[np.asarray(m.triangles)] for m in meshes
                 if validate.is_road_mesh(m.name) and len(m.triangles)]
        over = validate._Cover(np.concatenate(paved)).top
        solid_banks, bank_stats = banks.solid(
            meshes, frame.to_ac(c["xy"][:, 0], c["xy"][:, 1], c["z"]), np.maximum(sec["half_left"], sec["half_right"]),
            c["s"], lambda xz: np.isfinite(over(xz)))
        meshes += solid_banks
    used = {m.material for m in meshes}
    look = gmap.look if gmap is not None else grass.TASMANIA
    if gmap is not None:
        aside = TOWN_ASIDE_M * normals(c["heading"])[::10]
        beside = list(gmap.classes(np.vstack([c["xy"][::10] + aside, c["xy"][::10] - aside])))
        look = grass.on_moor(grass.in_town(look, beside), beside)
    scene = Scene(
        frame=frame,
        meshes=meshes,
        materials={
            # The road's materials are those its chunks use: road, road_plain, gravel, gravel_narrow, dirt,
            # dirt_narrow.
            **{name: Material(name, texture=mesh.ROAD_TEXTURE[name])
               for name in sorted({m.material for m in meshes if m.material in mesh.ROAD_TEXTURE})},
            **({mesh.RACE_ROAD: Material(mesh.RACE_ROAD, texture=mesh.RACE_ROAD)} if mesh.RACE_ROAD in used else {}),
            "grass": Material("grass", texture=look.verge if place is None else mesh.race_verge(look.verge)),
            # A roundabout island's kerb (`core.roundabouts`), and a bridge's kerb strip.
            **({rb_core.KERB_MATERIAL: Material(rb_core.KERB_MATERIAL, texture=rb_core.KERB_TEXTURE)}
               if rb_core.KERB_MATERIAL in used else {}),
            # A kerbed town road's footpaths, asphalt or concrete (`core.kerbs`); its kerbs are the island's concrete.
            **{name: Material(name, texture=tex) for name, tex in kerbs_core.PATH_TEXTURES.items() if name in used},
            # The pram ramps' TGSIs (`core.kerbs`), our own yellow texture.
            **({kerbs_core.TGSI_MATERIAL: Material(kerbs_core.TGSI_MATERIAL, texture=rules.tactile)}
               if kerbs_core.TGSI_MATERIAL in used else {}),
            # The bridges over the route: their concrete and its darker underside (`core.crossing_roads`).
            **{name: Material(name, texture=crossing_roads.CONCRETE_TEXTURE, properties=props)
               for name, props in crossing_roads.KN5_PROPERTIES.items() if name in used},
            # The old masonry bridges' stone (`core.stone_arches`).
            **{name: Material(name, texture=texture, properties=props)
               for name, (texture, props) in stone_arches.MATERIAL_TABLE.items() if name in used},
            # The retaining walls' faces (`core.retaining_walls`).
            **{name: Material(name, texture=texture, properties=props)
               for name, texture, props in retaining_walls.LOOKS.values() if name in used},
            # The timber ones' planks, logs and white paint (`core.timber_bridges`).
            **{name: Material(name, texture=texture, properties=props)
               for name, (texture, props) in timber_bridges.MATERIAL_TABLE.items() if name in used},
            # The terrain's materials: `terrain` alone, or with a vegetation map those of its ground classes, each
            # with its look's texture (the arid look's cut batters are red, `grass.ARID`).
            **{c.material: Material(c.material, texture=look.texture(c)) for c in grass.CLASSES if c.material in used},
            "rail": Material("rail", texture="steel"),
            # A tunnel's light fittings (`core.tunnels`), lit by CSP (`package.ext_config_ini(tunnel_lights=)`).
            **({tunnels_core.LIGHT_MATERIAL: Material(tunnels_core.LIGHT_MATERIAL, texture=tunnels_core.LIGHT_TEXTURE,
                                                      properties=tunnels_core.LIGHT_PROPERTIES)}
               if tunnels_core.LIGHT_MATERIAL in used else {}),
            # The footbridges' and rail bridges' ballast and the paths' surfaces (`core.rail_and_paths`); their
            # concrete is the crossing roads' bridges' (above), and their steel the guard rails'.
            **{name: Material(name, texture=rail_and_paths.TEXTURES[name])
               for name in sorted(lines_built.materials - {"rail"} - set(crossing_roads.KN5_PROPERTIES))},
            # The railway lines' and the level crossings' (`core.railways`).
            **({railways.BED: Material(railways.BED, texture="ballast")} if railways.BED in used else {}),
            **railways.materials(used),
            **({"water": Material("water", texture="water")} if water else {}),
            # The furniture's materials (plain, reflectors, the boards' faces) all draw on the one atlas.
            **{name: Material(name, furniture.MATERIAL, properties=furniture.KN5_PROPERTIES.get(name))
               for name in sorted({m.material for m in furn})},
            # The signals' and blades' (`core.signals`): their own KN5 values, the boards' and blades' faces brighter
            # at night, and the amber lenses flashing (`package.ext_config_ini`); or, cycling, every lens on
            # `signal_lens`, lit by the track script (`signals.cycle_script`).
            **{name: Material(name, signals.TEXTURE, properties=signals.KN5_PROPERTIES[name],
                              night_diffuse=signals.NIGHT_DIFFUSE.get(name))
               for name in sorted({m.material for m in sig.meshes if m.renderable})},
            # The regulatory signs' and zebras' (`core.signs`): the faces brighter at night, no specular.
            **{name: Material(name, signs_core.TEXTURE, properties=signs_core.KN5_PROPERTIES[name],
                              night_diffuse=signs_core.NIGHT_DIFFUSE.get(name))
               for name in sorted({m.material for m in sgn.meshes if m.renderable})},
            # The road authority's own signs (`core.sign_boards`).
            **{name: Material(name, sign_boards.TEXTURE, properties=sign_boards.KN5_PROPERTIES[name],
                              night_diffuse=sign_boards.NIGHT_DIFFUSE.get(name))
               for name in sorted({m.material for m in real.meshes if m.renderable})},
            # The parking signs' and paint (`core.parking`): the faces brighter at night, no specular.
            **{name: Material(name, parking_core.TEXTURE, properties=parking_core.KN5_PROPERTIES[name],
                              night_diffuse=parking_core.NIGHT_DIFFUSE.get(name))
               for name in sorted({m.material for m in park.meshes if m.renderable})},
            **({lane_marks.MATERIAL: Material(lane_marks.MATERIAL, lane_marks.TEXTURE,
                                              properties=lane_marks.KN5_PROPERTIES)}
               if lane_paint.meshes or sig_lines.meshes or held.meshes or centre_paint.meshes else {}),
            **({lane_marks.YELLOW: Material(lane_marks.YELLOW, lane_marks.YELLOW, properties=lane_marks.KN5_PROPERTIES)}
               if lane_marks.YELLOW in textures else {}),
             **speed_humps.materials(used),
            **({road_wear.MATERIAL: road_wear.material()} if worn.meshes else {}),
            **wired.materials(),
            **rail_wired.materials(),
            **stations.materials,
            # The bus stops' (`core.bus_stops`): the signs' faces brighter at night, no specular.
            **{name: m for name, m in bus_core.materials().items() if any(x.material == name for x in bus.meshes)},
            # The closures' (closure, closure_retro) and the police cars' (with their own KN5 and night values).
            **(closed.materials if closed is not None else {}),
            **(taped.materials if taped is not None else {}),
            # The gates' and cattle grids' (`core.gates`), and the fords' water.
            **(gated.materials if gated is not None else {}),
            **(gates_core.water_materials() if ford_water else {}),
            **fenced.materials,
            **mapped.materials,
            **boxes.materials,
            **items.materials,
            **fade_materials,
            **race_materials,
        },
        textures=textures,
    )
    for name, m in scene.materials.items():  # dry country's loose roads
        scene.materials[name] = replace(m, texture=look.road(m.texture))
    scene.save(out)
    water_summary = water_core.summary(water)
    work.write_json(STAGE, "water.json", water_summary)
    ground_summary = {"source": " + ".join(a.dataset for a in gmap.attributions) if gmap is not None and len(gmap)
                      else ground_note}
    if gmap is not None:
        ground_summary |= {"areas": len(gmap), **_ground_shares(meshes, frame, c["xy"])}
        if look.key.startswith(grass.TASMANIA.key):  # its heath's where heath outweighs moorland near the road
            look = grass.tasmania_look(ground_summary["within_250m"], look)
            if look is not grass.TASMANIA:
                ground_summary["look"] = look.key
        else:  # the mainland's (`core.landcover`): which look, and why
            ground_summary |= {"look": look.key, "arid_share": round(float(getattr(gmap, "arid_share", 0.0)), 3),
                               **({"savanna_crown_cover": round(gmap.savanna_cover, 2)}
                                  if getattr(gmap, "savanna_cover", None) is not None else {}),
                               "cut_batters": bool(gmap.cuts), "cut_m2": _cut_area(meshes),
                               **({"missing": list(gmap.notes)} if gmap.notes else {})}
        if gmap.months:
            ground_summary["months"] = list(gmap.months)
    work.write_json(STAGE, "grass.json", ground_summary)
    credits = list(gmap.attributions if gmap is not None else ())
    if rail_meshes or any(r["drawn"] for r in lines_built.records):
        credits.append(OSM_LINES)  # footbridges, rail bridges and the lines under the route's bridges
    published = [b["masonry"]["name"] for b in (decks.bridges if decks else ())
                 if b.get("masonry", {}).get("by") == "published"]
    if published:  # the old bridges' arch spans
        credits.append(masonry_bridges.attribution(published))
    if region.bridge_register_attribution is not None and any(b.get("timber") for b in (decks.bridges if decks else ())):
        credits.append(region.bridge_register_attribution)
    for source in sorted({s for w in water for s in w.sources}):  # "" is the region's own map
        credit = region.waterways_credits.get(source) if source else region.waterways_attribution
        if credit is not None:
            credits.append(credit)
    if items.meshes:
        credits.append(OSM_STREET_ITEMS)
    if stations.meshes:
        credits.append(OSM_PLATFORMS)
    if sand and gmap is not None and gmap.yards is not None:
        credits.append(OSM_SAND)
        # A vegetation map has bare sand of its own (TASVEG's `OSM`), so the two make up one list of it.
        combined.write(out, "sand", [combined.Item(s.shape, [OSM_SAND], {"kind": "beach" if s.beach else "sand"})
                                     for s in sand], region.to_lonlat(), chosen=True)
    combined.write(out, "water", _combined_water(water, region), region.to_lonlat())
    credits += path_credits  # a council's footpaths, where any runs beside the road
    credits += fence_credits
    credits += light_credits  # the mapped street lights, where any stands beside the road
    credits += speed_credits  # the speed zones, where the signs used one
    credits += posted_credits  # the road authority's own signs, where one was drawn
    credits += [OSM_SPEED_CAMERAS] * bool(guide and guide["cameras"])
    work.write_json(STAGE, "attributions.json", [asdict(a) for a in credits])
    if settings.preview_obj:
        scene.write_obj(out / "preview.obj")

    by_kind: dict[str, list[int]] = {}
    for m in meshes:
        kind = m.name.split("_")[0] + ("" if not m.name[:1].isdigit() else "_T" if "_T" in m.name else
                                       "_V" if "_V" in m.name else "_J" if "_J" in m.name else "")
        by_kind.setdefault(kind, []).append(len(m.positions))
    return {
        "meshes": len(meshes),
        "vertices": int(sum(len(m.positions) for m in meshes)),
        "triangles": int(sum(len(m.triangles) for m in meshes)),
        "max_vertices_in_a_mesh": int(max(len(m.positions) for m in meshes)),
        "by_kind": {k: {"meshes": len(v), "vertices": int(sum(v))} for k, v in by_kind.items()},
        "frame": [frame.e0, frame.n0, frame.h0],
        "guard_rails": rail_stats,
        "furniture": furn_stats,
        "signals": sig.stats,
        "signs": sgn.stats,
        "fences": fenced.stats,
        "mapped_fences": mapped.stats,
        **({"letterboxes": boxes.stats} if boxes.meshes else {}),
        **({"street_items": items.stats} if items.stats else {}),
        **({"solid_banks": bank_stats} if bank_stats is not None else {}),
        "water": water_summary,
        "ground": ground_summary,
    } | ({"race_track": race_stats} if race_stats is not None else {}) | (
        {"junctions": junction_stats} if junction_stats is not None else {}) | (
        {"driveways": driveway_stats} if driveway_stats is not None else {}) | (
        {"crossing_roads": cross_stats} if cross_stats is not None else {}) | (
        {"rail_and_paths": lines_built.stats} if lines_built.records else {}) | (
        {"railways": {**line_stats, **level.stats}} if rail_meshes or level.records else {}) | (
        {"bridges": decks.stats} if decks else {}) | ({"gates": gated.stats} if gated is not None else {}) | (
        {"ford_water": len(ford_water)} if ford_water else {}) | ({"dry_fords": dry_fords} if dry_fords else {}) | ({"tunnels": tun.stats} if tun else {}) | ({"kerbs": kerb_stats} if kerb_stats is not None else {}) | (
        {"parking": park.stats} if park.stats else {}) | (
        {"lane_marks": lane_paint.stats} if lane_paint.records else {}) | (
        {"centre_lines": centre_paint.stats} if centre_paint.records else {}) | (
        {"signal_lines": sig_lines.stats} if sig_lines.records else {}) | (
        {"hold_lines": held.stats} if held.records else {}) | (
        {"bus_stops": bus.stats} if bus.records else {}) | (
        {"speed_humps": humps.stats} if humps.records else {}) | (
        {"road_wear": worn.stats} if worn.meshes else {}) | (
        {"tram_wires": wired.stats} if wired.meshes else {}) | (
        {"rail_wires": rail_wired.stats} if rail_wired.meshes else {}) | (
        {"platforms": stations.stats} if stations.stats else {}) | (
        {"retaining_walls": walls.stats()} if walls is not None else {}) | (
        {"speed_limits": {k: v for k, v in speed_summary.items() if k != "disagree"}
         | ({"disagree_stretches": len(speed_summary["disagree"])} if "disagree" in speed_summary else {})}
        if speed_summary is not None else {})
