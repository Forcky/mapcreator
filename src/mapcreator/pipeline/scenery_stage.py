"""Stage 4b: trees, buildings and power lines around the road, as a second scene the track stage merges.

Trees and buildings stand within the scenery reach of the centreline (`core.reach`, 600 m), and power-line
supports anywhere on the terrain (695 m).
Trees come from the region's individual-crown canopy model when one is
configured (Tasmania's 2 m CHM mirror), and then every crown in the corridor is
kept, at its own height. Otherwise they're made-up positions in ESA WorldCover
tree cover, thinned with distance and, near the road, capped per km. Where the region
has a vegetation map (TASVEG in Tasmania), each tree's kind comes from the community it
stands in (`core.species`): crowns are only retyped, while made-up trees are also
dropped where the map has none. Beside the City of Hobart's own kerbs, its street trees
stand in the nature strips and footpaths in place of those trees (`core.street_trees`). Buildings come from the
region's footprint layer, and power lines from the region's power source
(`core.power`): towers or poles, and wires, with colliders on the supports a car
can reach.

Trees are 3D models in a Custom Shaders Patch Tree FX list (`treefx/`), which
only CSP reads; the KN5 has no trees of its own. The track stage packs the list
and models into the track's extension folder. Tree ferns are added to that list
under wet forest and rainforest, and heath, scrub and gorse bushes where the
maps have them, at estimated positions (`core.ferns`, `core.shrubs`). Tree FX
has no physics, so the trunks a car can reach get invisible colliders here
(`scenery.trunk_colliders`).
Buildings (`core.buildings`) stand on their footprints with the kind, storeys and roof their source gives or the
block suggests; an invisible collider round each one's street storey stops cars, and the rest is visual only.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core import canopies, car_parks, garage_doors, house_drives, playgrounds, sports_grounds
from mapcreator.core import coarse_ground, combined, keep_right
from mapcreator.core import damp as damp_core
from mapcreator.core import mesh as base_mesh
from mapcreator.core import farm_rows
from mapcreator.core import ferns as ferns_core
from mapcreator.core import far_ground, landmarks
from mapcreator.core import junctions, power, reach, scenery, species, sprites, stub_closures, stubs, treefx
from mapcreator.core import shrubs as shrubs_core
from mapcreator.core import bridges as bridges_core
from mapcreator.core import bus_stops as bus_core
from mapcreator.core import buildings as buildings_core
from mapcreator.core import crossing_roads
from mapcreator.core import gates as gates_core
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import motorways
from mapcreator.core import mapped_trees as mapped_core
from mapcreator.core import over_streets, parked_cars, police_car
from mapcreator.core import pram_ramps as pram_core
from mapcreator.core import railways, roof_panels
from mapcreator.core import streets as streets_core
from mapcreator.core import retaining_walls
from mapcreator.core import ramps as ramps_core
from mapcreator.core import roundabouts as rb_core
from mapcreator.core import platforms, tram_wires
from mapcreator.core import tunnels as tunnels_core
from mapcreator.core import water as water_core
from mapcreator.core.race import barriers as race_barriers
from mapcreator.core.scene import Material, Scene
from mapcreator.job import Job
from mapcreator.pipeline import drawn_once, joins, mesh_stage, profile_stage, race_track, route_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.esa import worldcover
from mapcreator.providers.meta import canopy as meta_canopy
from mapcreator.providers.base import (OSM_BUILDING_HEIGHTS, OSM_BUILDINGS, OSM_FUEL, OSM_PARKING, OSM_PLAYGROUNDS,
                                       OSM_SPORTS, OSM_STREETS, OSM_TREES)
from mapcreator.regions import job_region

log = logging.getLogger(__name__)

STAGE = "04b_scenery"


def _seed(job: Job) -> int:
    return int(hashlib.sha256(job.track_id.encode()).hexdigest()[:8], 16)


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    region = job_region(job.waypoints)
    combined.clear(work.stage(STAGE))
    c = work.arrays(profile_stage.STAGE, "centreline.npz")
    sec = work.arrays(section_stage.STAGE, "section.npz")
    # The mesh stage's frame, worked out the same way, so the two stages can run side by side (runner.py).
    frame = mesh_stage.frame_for(c["xy"], c["z"], joins.load(work))
    rng = np.random.default_rng(_seed(job))
    xy = c["xy"]
    centre = shapely.LineString(xy)
    half = float(max(sec["half_left"].max(), sec["half_right"].max()))
    road_clear = centre.buffer(half + base_mesh.VERGE_M + scenery.CLEAR_OF_VERGE_M)
    building_clear = centre.buffer(half + scenery.BUILDING_CLEAR_M)
    # Kerbed town stretches (`core.kerbs`): trees at the kerb or behind the footpath, buildings off the footpath.
    kerbed = kerbs_core.Kerbs.from_section(sec)
    if kerbed is not None:
        road_clear, building_clear = kerbs_core.clear_zones(xy, c["heading"], sec["half_left"], sec["half_right"],
                                                            kerbed, base_mesh.VERGE_M + scenery.CLEAR_OF_VERGE_M,
                                                            scenery.BUILDING_CLEAR_M)
    if "own_edges" in sec:  # a motorway's sides are kept clear of trees further out (`core.motorways`)
        sides = motorways.cleared(xy, c["run"], work.read_json(route_stage.STAGE, "runs.json"), sec["own_edges"], half)
        road_clear = road_clear if sides is None else road_clear.union(sides)
        if kerbed is None:
            building_clear = motorways.beside(xy, np.maximum(sec["half_left"], sec["half_right"]), scenery.BUILDING_CLEAR_M)
    attributions = []
    # Side roads (`core.junctions`): trees, buildings and power-line supports are kept off each for its first 100 m
    # as they are off the road, and off its stub, flares included (`core.stubs`). They're taken out after everything
    # else is chosen, and the rest keep their random draws, so nothing else in the scenery changes.
    found = route_stage.junctions(work, job)
    mouths = junctions.mouths(found, c["s"], xy, c["heading"], sec["half_left"], sec["half_right"],
                              stubs=stubs.by_junction(section_stage.stubs(work, job))) if found else []
    # Roundabouts the route drives (`core.roundabouts`): the same off the rest of each ring, its exits' stubs and its
    # island (all of a small one; on a big one, its edge), from the section stage's plan.
    rings = section_stage.roundabouts(work, job)
    # Roads crossing the route (`core.crossing_roads`): the same off each road drawn under the route's bridges or
    # beyond a bridge over it, and from under each of those bridges.
    crossing = section_stage.crossing_roads(work)
    crossing = crossing if crossing and (crossing["roads"] or crossing["decks"]) else None
    # Slip ramps (`core.ramps`): the same off each ramp's taper, gore, stub and nose island.
    ramps = section_stage.ramps(work, job)
    # Driveways, service roads, tracks and private roads (`junctions.find_driveways`): trees only, off each one's first
    # 30 m and CLEAR_OF_VERGE_M beyond its edge. A house or a power pole beside a driveway stays where it is.
    ways = route_stage.driveways(work, job)
    drive = junctions.mouths(ways, c["s"], xy, c["heading"], sec["half_left"], sec["half_right"])
    cleared: dict | None = {} if mouths or rings or crossing or ramps else None

    def side_roads_zone(beyond_m: float):
        parts = [g for g in (junctions.zone(mouths, c["s"], xy, beyond_m), rb_core.zone(rings, beyond_m),
                             crossing_roads.zone(crossing, beyond_m), ramps_core.zone(ramps, beyond_m))
                 if g is not None]
        return shapely.unary_union(parts) if parts else None

    dem = region.elevation(settings)
    dem.load_corridor(xy, profile_stage.CORRIDOR_M)
    dem = mesh_stage.level_railways(coarse_ground.to_road(dem, c), work, c, sec, region, settings)

    # Buildings first: trees must not grow through roofs.
    footprints: list = []
    records: list = []  # the footprints as `core.buildings.Building`s: kind, levels, height, roof shape
    buildings_note = None
    stations: list = []  # petrol stations, as mapped (`core.canopies`)
    parks: list = []  # and car parks (`core.car_parks`)
    pitches: list = []  # and sports grounds (`core.sports_grounds`)
    plays: list = []  # and playgrounds (`core.playgrounds`)
    streets: list = []  # the ground of the streets, driveways, tracks and paths beside the road (`core.streets`)
    if region.buildings is not None:
        bbox = reach.scenery_box(xy)
        try:
            if region.building_records is not None:
                records = region.building_records(bbox, settings)
            else:
                records = [buildings_core.Building(p) for p in region.buildings(bbox, settings)]
        except Exception as e:  # noqa: BLE001 - any source failure costs the buildings, not the track
            log.warning("building footprints unavailable (%s: %s); building without them", type(e).__name__, e)
            records, buildings_note = [], "unavailable"
        if buildings_note is None and race_track.venue(work) is None:  # as the mesh stage paves them
            everything = [b.poly for b in records]
            parks = mesh_stage.mapped_car_parks(region, settings, xy, everything)
            pitches = mesh_stage.mapped_sports_grounds(region, settings, xy)
            plays = mesh_stage.mapped_playgrounds(region, settings, xy)
            beside = mesh_stage.beside_streets(region, settings, xy, everything)
            streets = beside[streets_core.SEALED] + beside[streets_core.BARE]
            streets += [g for kind in mesh_stage.beside_paths(
                region, settings, c, sec, section_stage.house_drives(work)).values() for g in kind]
            if through := over_streets.mark(records, mesh_stage.mapped_streets(region, settings, bbox)):
                log.info("buildings with a street through them: %d", through)
        if race_track.on_streets(work):
            records = buildings_core.cut_back(records, building_clear)
        records = scenery.select_buildings(records, xy, building_clear, scenery.BUILDING_REACH_M)
        footprints = [b.poly for b in records]
        stations = mesh_stage.petrol_stations(region, settings, xy) if records else []
        if canopies.mark_fuel(records, stations) or canopies.grounds(stations):
            attributions.append(OSM_FUEL)
        if footprints:
            attributions += buildings_core.credits({b.source for b in records}, region)
            if any(b.osm for b in records) and OSM_BUILDINGS not in attributions:
                attributions.append(OSM_BUILDING_HEIGHTS)
            combined.write(work.stage(STAGE), "buildings", _combined_buildings(records, region), region.to_lonlat())
    # Trees stay out of every footprint chosen, even one a side road takes out, so the trees elsewhere don't change.
    built = (shapely.unary_union([b.buffer(3.0) for b in footprints] + canopies.forecourts(stations, records))
             if footprints else None)
    keep_buildings = None
    if (mouths or rings or crossing or ramps) and footprints:
        side_roads = side_roads_zone(scenery.BUILDING_CLEAR_M)
        keep_buildings = ~shapely.intersects(side_roads, over_streets.on_the_ground(records))
        cleared["buildings"] = int((~keep_buildings).sum())

    # A race track's own buildings, pit lane and traps (`core.race`), which the mesh stage has built by now
    # (`runner.run_stages`): no ordinary building over them, nor tree or power pole on them.
    race_area = race_track.built_over(work, mesh_stage.STAGE)
    race_cleared = {}
    if race_area is not None and footprints:
        over = shapely.area(shapely.intersection(race_area, footprints)) > RACE_OVERLAP_M2
        race_cleared["buildings"] = int((over if keep_buildings is None else over & keep_buildings).sum())
        keep_buildings = ~over if keep_buildings is None else keep_buildings & ~over

    vmap, vegetation_note = None, None
    if region.vegetation is not None:
        try:
            vmap = region.vegetation(xy, scenery.TREE_REACH_M + 10, settings)  # None without a mirror
        except Exception as e:  # noqa: BLE001 - any source failure costs the tree kinds, not the trees
            log.warning("vegetation map unavailable (%s: %s); trees typed by height alone", type(e).__name__, e)
            vegetation_note = "unavailable"

    canopy = _canopy(region, settings, xy)
    tree_credits = []  # what the trees that aren't mapped one by one stand by
    tree_region = centre.buffer(scenery.TREE_REACH_M).difference(road_clear)
    dropped = 0
    if canopy is not None:
        cxy, ch = canopy.crowns()
        shapely.prepare(tree_region)
        inside = shapely.contains_xy(tree_region, cxy[:, 0], cxy[:, 1]) if len(cxy) else np.zeros(0, bool)
        least = min(getattr(canopy, "min_tree_m", scenery.CROWN_HEIGHT_M[0]), scenery.CROWN_HEIGHT_M[0])
        trees = scenery.Trees(cxy[inside], np.clip(ch[inside], least, scenery.CROWN_HEIGHT_M[1]))
        trees = scenery.without_far_saplings(trees, xy)
        source = "canopy model"
        tree_credits.extend(getattr(canopy, "attributions", None) or [_attr("mapcreator.providers.tas_list.canopy")])
        attributions.extend(tree_credits)
    else:
        cover = worldcover.WorldCover(settings.cache_dir, region.epsg)
        cover.load_corridor(xy, scenery.TREE_REACH_M + 20)
        cand = scenery.candidates_from_cover(tree_region, rng)
        is_tree = cover.classes(cand[:, 0], cand[:, 1]) == worldcover.TREE
        source = "ESA WorldCover"
        attributions.append(worldcover.ATTRIBUTION)
        tree_credits.append(worldcover.ATTRIBUTION)
        if settings.meta_canopy and is_tree.any():
            # WorldCover's 10 m tree class over-calls forest by about half; Meta/WRI's canopy map trims it to
            # within about 20% of LiDAR (mapcreator#8). Only a mask: it's too coarse to place or size a tree.
            try:
                meta = meta_canopy.MetaCanopy(settings.cache_dir, region.epsg)
                meta.load_corridor(xy, scenery.TREE_REACH_M + 20)
                is_tree &= meta.canopy_near(cand[:, 0], cand[:, 1])
                source = "ESA WorldCover + Meta/WRI canopy"
                attributions.append(meta_canopy.ATTRIBUTION)
                tree_credits.append(meta_canopy.ATTRIBUTION)
            except Exception as e:  # noqa: BLE001 - the mask only refines WorldCover; without it, WorldCover alone
                log.warning("Meta/WRI canopy unavailable (%s: %s); trees from WorldCover alone", type(e).__name__, e)
                source = "ESA WorldCover (Meta/WRI canopy unavailable)"
        cand = cand[is_tree]
        trees = scenery.Trees(cand, scenery.heights_for_cover(len(cand), rng))

    if built is not None and len(trees):
        shapely.prepare(built)
        trees = trees.subset(~shapely.contains_xy(built, trees.xy[:, 0], trees.xy[:, 1]))
    trees = scenery.keep_trees(trees, xy, float(c["s"][-1]), rng, real_crowns=canopy is not None)
    if vmap is not None and canopy is None and len(trees):
        # Made-up trees go where the vegetation map says there are none, and thin out in paddocks and towns. After
        # the per-km cap, so treeless country stays open and the total falls, rather than the cap refilling its
        # budget with trees from elsewhere.
        keep = vmap.keep_made_up(trees.xy, tree_region, rng, mask_agreed=source.endswith("Meta/WRI canopy"))
        dropped, trees = int((~keep).sum()), trees.subset(keep)
    # Where the state has mapped its towns' trees one by one, those stand instead (`with_mapped`).
    town_trees, credited = None, len(attributions)
    if canopy is None:
        trees, town_trees = _town_trees(region, settings, trees, xy, tree_region, built, attributions,
                                         np.random.default_rng(_seed(job) ^ TOWN_SEED))
    town_credits = attributions[credited:]
    # Mapped rivers, lakes and dams (`core.water`, drawn by the mesh stage, which runs beside this one): trees stand on
    # their banks.
    water, water_moved = _mapped_water(region, settings, xy, dem), 0
    if water is not None and len(trees):
        places, dry = water_core.onto_banks(water, trees.xy, xy)
        water_moved = int((places != trees.xy).any(axis=1).sum())
        trees, water_left_out = trees.moved_to(places).subset(dry), int((~dry).sum())
    else:
        water_left_out = 0
    # Trees and rows of trees as OpenStreetMap maps them (`core.mapped_trees`), where no canopy model shows the real crowns,
    # added after the made-up ones and in place of those they stand among. Their draws are their own, so no other changes.
    mapped_fam, mapped_gone = None, None
    if canopy is None:
        trees, mapped_fam, mapped_gone = _mapped_trees(region, settings, trees, vmap, c, road_clear, footprints, water)
    # A council's street trees beside its own kerbs (`core.street_trees`), added after the others, and the generic
    # trees they replace in the reserve there, left out as a side road's are: after every tree has had its random draws.
    # The street trees draw from their own generator. So every other tree is exactly as it would be without them, and a
    # road without them is built exactly as before.
    street_rng = np.random.default_rng(_seed(job) ^ STREET_SEED)
    credited = len(attributions)
    trees, street_fam, replaced, street_summary = _street_trees(region, settings, trees, c, sec, kerbed, road_clear,
                                                                footprints, canopy is not None or trees.is_measured,
                                                                attributions,
                                                                street_rng, _standard_paths(work, kerbed))
    council_credits = attributions[credited:]
    council = street_fam != None if street_fam is not None else np.zeros(len(trees), bool)  # noqa: E711 - an array's None
    as_mapped = np.zeros(len(trees), bool)
    if mapped_fam is not None:  # each keeps the kind and the height it was given, as a council's tree does
        as_mapped[:len(mapped_fam)] = mapped_fam != None  # noqa: E711
        fixed = np.empty(len(trees), dtype=object)
        fixed[:len(mapped_fam)] = mapped_fam
        if street_fam is not None:
            fixed[council] = street_fam[council]
        street_fam = fixed
        gone = np.r_[mapped_gone, np.zeros(len(trees) - len(mapped_gone), bool)]
        replaced = gone if replaced is None else replaced | gone
    # On coarse ground the mesh stage carves the gully under a bridge's open span (`bridges.carved`): the trees there
    # stand on it. It runs beside this stage, so its plan is worked out here again, without side roads' mouths, which
    # only ever shorten an open span.
    on_ground = bridges_core.carved(dem.sample, c, sec, bridges_core.plan(
        c, under=bridges_core.under_stations(c, route_stage.crossings(work) + route_stage.crossing_lines(work)
                                             + bridges_core.own_crossings(c)),
        masonry=mesh_stage.masonry(c, work.read_json(route_stage.STAGE, "runs.json"), region)))
    # Over a tunnel's box the mesh stage raises the ground to cover it (`tunnels.covered`): the trees there stand on
    # that. Its plan keeps clear of the same mouths, so it's the mesh stage's.
    tunnel_plan = tunnels_core.plan(c, mouths=mesh_stage.mouths_as_planned(work, job, c, sec))
    on_ground = tunnels_core.covered(on_ground, c, sec, tunnel_plan)
    ground = on_ground(trees.xy[:, 0], trees.xy[:, 1]) if len(trees) else np.zeros(0)
    ok = np.isfinite(ground)
    trees, ground = trees.subset(ok), ground[ok]
    street_fam = street_fam[ok] if street_fam is not None else None
    council, as_mapped = council[ok], as_mapped[ok]
    replaced = replaced[ok] if replaced is not None else None
    street = street_fam != None if street_fam is not None else None  # noqa: E711 - an object array's None
    keep_trees = island_edges = None
    if mouths or rings or crossing or ramps:
        side_roads = side_roads_zone(base_mesh.VERGE_M + scenery.CLEAR_OF_VERGE_M)
        shapely.prepare(side_roads)
        keep_trees = ~shapely.contains_xy(side_roads, trees.xy[:, 0], trees.xy[:, 1])
        # The clear edge of each big roundabout's island: its trees are looked at below, once their heights are known.
        island_edges = rb_core.island_edges(rings, base_mesh.VERGE_M + scenery.CLEAR_OF_VERGE_M)
        cleared["trees"] = int((~keep_trees).sum())
    driveways_cleared = None
    if drive:
        lanes = junctions.zone(drive, c["s"], xy, scenery.CLEAR_OF_VERGE_M)
        shapely.prepare(lanes)
        on_lane = shapely.contains_xy(lanes, trees.xy[:, 0], trees.xy[:, 1]) if len(trees) else np.zeros(0, bool)
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~on_lane if keep_trees is None else keep_trees & ~on_lane
        driveways_cleared = {"found": len(drive), "trees": before - int(keep_trees.sum())}
    # The tape and sign across each side track's mouth (`stub_closures.place_tracks`, the mesh stage's): no tree
    # between them and a car on its way to them (`stub_closures.sight_lines`), on the ground as found here.
    sight = stub_closures.sight_lines(ways, c, sec, on_ground)
    sight_cleared = None
    if sight is not None:
        in_view = stub_closures.sight_blocked(sight, trees.xy, trees.height)
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~in_view if keep_trees is None else keep_trees & ~in_view
        sight_cleared = before - int(keep_trees.sum())
    # Nor in a ford's water (`core.gates`).
    fords_file = work.root / profile_stage.STAGE / gates_core.FORDS_FILE
    fords = work.read_json(profile_stage.STAGE, gates_core.FORDS_FILE)["fords"] if fords_file.exists() else []
    ford_cleared = 0
    if fords and len(trees):
        wet = gates_core.in_water(fords, c, sec, trees.xy, ground)
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~wet if keep_trees is None else keep_trees & ~wet
        ford_cleared = before - int(keep_trees.sum())
    if race_area is not None and len(trees):
        off = race_area.buffer(scenery.CLEAR_OF_VERGE_M)
        shapely.prepare(off)
        on_race = shapely.contains_xy(off, trees.xy[:, 0], trees.xy[:, 1])
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~on_race if keep_trees is None else keep_trees & ~on_race
        # Nor between the track and the barriers that keep the cars off what's behind them.
        keep_trees &= ~race_barriers.in_the_run_off(trees.xy, *race_track.tarmac_and_barriers(
            work, mesh_stage.STAGE, race_track.tarmac(xy, c["heading"], sec["half_left"], sec["half_right"])))
        race_cleared["trees"] = before - int(keep_trees.sum())
    if replaced is not None:
        keep_trees = ~replaced if keep_trees is None else keep_trees & ~replaced
    # Pram ramps (`core.pram_ramps`, the section stage's plan): no tree on a ramp or its wings, which are road.
    ramps_zone = pram_core.zone(section_stage.pram_ramps(work, job), c["s"], xy, c["heading"], sec["half_left"],
                                sec["half_right"], section_stage.stubs(work, job))
    pram_cleared = 0
    if ramps_zone is not None and len(trees):
        shapely.prepare(ramps_zone)
        on_ramp = shapely.contains_xy(ramps_zone, trees.xy[:, 0], trees.xy[:, 1])
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~on_ramp if keep_trees is None else keep_trees & ~on_ramp
        pram_cleared = before - int(keep_trees.sum())
    # Bus stops (`core.bus_stops`, the section stage's plan): no tree through a shelter or a stop's post, nor through a
    # tram wire's pole (`core.tram_wires`).
    stops_zone = _with(bus_core.zone(section_stage.bus_stops(work, job), section_stage.verge_road(c, sec)),
                       tram_wires.zone(section_stage.tram_poles(work)))
    stops_cleared = 0
    if stops_zone is not None and len(trees):
        shapely.prepare(stops_zone)
        at_stop = shapely.contains_xy(stops_zone, trees.xy[:, 0], trees.xy[:, 1])
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~at_stop if keep_trees is None else keep_trees & ~at_stop
        stops_cleared = before - int(keep_trees.sum())
    # Nor in a retaining wall, or on the bank it holds back (`core.retaining_walls`, the section stage's plan), but a
    # council's street trees stand at its kerb.
    walls_zone = retaining_walls.clear_zone(section_stage.retaining_walls(work), xy, c["heading"])
    walls_cleared = 0
    if not walls_zone.is_empty and len(trees):
        shapely.prepare(walls_zone)
        at_wall = shapely.contains_xy(walls_zone, trees.xy[:, 0], trees.xy[:, 1]) & ~council
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~at_wall if keep_trees is None else keep_trees & ~at_wall
        walls_cleared = before - int(keep_trees.sum())
    # Nor in a street, a driveway or a track beside the road (`core.streets`), or in a fence or wall, mapped or made up
    # (`core.mapped_fences`, `core.yard_fences`, `sports_grounds.fences`), or at a letterbox (`core.letterboxes`), but for a
    # council's street trees; and no made-up one in a car park, on a sports ground, in a playground or on a beach
    # (`core.sand`). A real one stands there, and no car is parked against it. A mapped tree often stands at a fence, or among
    # parked cars.
    streets_zone = shapely.union_all(streets).buffer(STREET_CLEAR_M) if streets else None
    grounds = parks + pitches + plays + sports_grounds.run_offs(pitches, shapely.LineString(xy))
    grounds += [s for s in mesh_stage.mapped_sand(region, settings, xy) if s.treeless] if race_area is None else []
    yards_zone = _with(streets_zone, shapely.union_all([p.shape for p in grounds]) if grounds and canopy is None else None)
    fenced = []
    if race_area is None:
        fences = mesh_stage.mapped_fences(region, settings, c, sec)[0]
        fenced = [f.line for f in fences] + section_stage.yard_fences(work)
        fenced += mesh_stage.court_fences(region, settings, c, fences) + mesh_stage.field_edge_lines(work)
        fenced += [shapely.Point(b.xy) for b in section_stage.letterboxes(work)]
    yards_zone = _with(yards_zone, shapely.union_all(fenced).buffer(FENCE_CLEAR_M) if fenced else None)
    if streets:
        attributions.append(OSM_STREETS)
    yards_cleared = 0
    if yards_zone is not None and len(trees):
        shapely.prepare(yards_zone)
        in_yard = shapely.contains_xy(yards_zone, trees.xy[:, 0], trees.xy[:, 1]) & ~council
        if as_mapped.any():
            in_yard[as_mapped] = (shapely.contains_xy(streets_zone, *trees.xy[as_mapped].T) if streets_zone is not None
                                  else False)
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~in_yard if keep_trees is None else keep_trees & ~in_yard
        yards_cleared = before - int(keep_trees.sum())
    # Nor on a railway, within reach of its trains (`core.railways`), or on a platform (`core.platforms`).
    rail_zone = _with(railways.zone(route_stage.rail_lines(work), railways.TREE_CLEAR_M),
                      platforms.zone(getattr(dem, "platforms", []), PLATFORM_CLEAR_M))
    rail_cleared = 0
    if rail_zone is not None and len(trees):
        shapely.prepare(rail_zone)
        on_rail = shapely.contains_xy(rail_zone, trees.xy[:, 0], trees.xy[:, 1])
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~on_rail if keep_trees is None else keep_trees & ~on_rail
        rail_cleared = before - int(keep_trees.sum())

    out = work.stage(STAGE)
    # Silos, tanks, towers, wind turbines and the like (`core.landmarks`): one standing on its own outline takes the
    # place of the building there, and no tree stands in one.
    on_ways = _with(_with(_with(side_roads_zone(power.ON_ROAD_MARGIN_M), ramps_zone), stops_zone), race_area)
    country, country_meshes, country_summary = _far_country(region, settings, c, dem, frame, attributions)
    work.write_json(STAGE, FAR_GROUND, country_summary)
    landmark_meshes, landmark_summary, standing = _landmarks(region, settings, job, c, sec, dem, frame, out,
                                                             attributions, on_ways, records, country)
    if standing and footprints:
        same = landmarks.standing_in(records, standing)
        keep_buildings = ~same if keep_buildings is None else keep_buildings & ~same
        landmark_summary["buildings_replaced"] = int(same.sum())
    bases = (shapely.unary_union([shapely.Point(a.xy).buffer(landmarks.base_radius(a) + LANDMARK_CLEAR_M)
                                  for a in standing]) if standing else None)
    if bases is not None and len(trees):
        shapely.prepare(bases)
        in_one = shapely.contains_xy(bases, trees.xy[:, 0], trees.xy[:, 1])
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~in_one if keep_trees is None else keep_trees & ~in_one
        landmark_summary["cleared_of_trees"] = before - int(keep_trees.sum())

    # In a vineyard or an orchard the trees the canopy map shows are mostly its own rows, which are planted below
    # (`core.farm_rows`): out they go, after every other tree has had its draws.
    farmed = _farms(region, settings, xy)
    own_rows = 0
    if farmed is not None and len(trees):
        in_rows = farm_rows.own_crowns(farmed.farms, trees.xy, trees.height,
                                         canopy is not None or trees.is_measured)
        if street is not None:
            in_rows &= ~street
        before = len(trees) if keep_trees is None else int(keep_trees.sum())
        keep_trees = ~in_rows if keep_trees is None else keep_trees & ~in_rows
        own_rows = before - int(keep_trees.sum())

    boards = []  # petrol stations' price boards, clear of all that's kept clear for a side road or a driveway too
    if stations and race_area is None:
        beside = [building_clear, junctions.zone(drive, c["s"], xy, 1.0), streets_zone]
        if mouths or rings or crossing or ramps:
            beside.append(side_roads_zone(scenery.BUILDING_CLEAR_M))
        kept = records if keep_buildings is None else [b for b, k in zip(records, keep_buildings) if k]
        boards = canopies.price_boards(stations, kept, xy, shapely.union_all([z for z in beside if z is not None]),
                                       [b.poly for b in kept])
    building_summary: dict = {}
    # A station's buildings and roofs stand on its platform (`core.platforms`).
    meshes = scenery.building_meshes(records, getattr(dem, "floor", dem.sample), frame, rng, keep=keep_buildings,
                                     summary=building_summary,
                                     centre_xy=xy, drawn_ground=base_mesh.beside_road(
                                         xy, c["z"], c["heading"], sec, kerbed.ribbon() if kerbed else None,
                                         dem.sample), boards=boards,
                                     doors=_garage_doors(region, settings, xy, section_stage.house_drives(work), footprints)
                                     if race_area is None else None, solar=_solar_share(region, xy),
                                     style=region.houses(xy) if getattr(region, "houses", None) else None)

    power_meshes, power_summary = _power(region, settings, xy, half, dem, frame, out, attributions, c, sec,
                                         blocked=_with(on_ways, island_edges))
    meshes += power_meshes + landmark_meshes + country_meshes
    where = vmap.at(trees.xy) if vmap is not None else None
    capped = 0
    if vmap is not None:
        # 90 m in forest, 45 m elsewhere: a paddock or town crown taller than that is an artefact.
        cap = vmap.height_caps(where)
        capped = int((trees.height > cap).sum())
        trees = trees.with_heights(np.minimum(trees.height, cap))
    # A street tree's family is its species', never the map's, and it keeps the height it was given.
    generic = ~street if street is not None else np.ones(len(trees), bool)
    families = None
    if vmap is not None:
        families = street_fam.copy() if street is not None else np.empty(len(trees), dtype=object)
        families[generic] = vmap.families(trees.xy[generic], trees.height[generic], where[generic])
    if families is not None and canopy is None:
        # A made-up tree's height was invented for a dry eucalypt; now its family is known, it gets one of its own.
        height = trees.height.copy()
        made_up = generic & ~trees.is_measured
        height[made_up] = species.made_up_heights(families[made_up], rng)
        trees = trees.with_heights(height)
    if island_edges is not None and len(trees):
        # Only now: a made-up tree has just been given its family's height, and a tall wet forest gum's trunk is thick.
        too_near = keep_trees & ~rb_core.off_the_edges(island_edges, trees.xy,
                                                       _trunk_heights(trees.height, street_fam))
        cleared["trees"] += int(too_near.sum())
        keep_trees = keep_trees & ~too_near
    kerb_ramps_cleared = 0
    if kerbed is not None and len(trees):
        # Beside a kerb, a tree whose trunk's collider would reach the kerb's hidden ramp (a road mesh) is left out, as
        # a side road's are: after its draws, now its height is known (`street_trees.clear_of_ramps`). A street tree
        # was placed clear of it already.
        from mapcreator.core import street_trees as st

        near = ~council & ~st.clear_of_ramps(trees.xy, _trunk_heights(trees.height, street_fam), xy, c["heading"],
                                             sec["half_left"], sec["half_right"], kerbed)
        if keep_trees is not None:
            near &= keep_trees
        kerb_ramps_cleared = int(near.sum())
        if kerb_ramps_cleared:
            keep_trees = ~near if keep_trees is None else keep_trees & ~near
    # No trunk's collider within SPAWN_CLEAR_M of a spawn of any layout (the validator's TRUNK_SPAWN_CLEARANCE_M, with
    # slack): a street tree at the kerb, or a footpath's tree moved nearer the road, could stand that close to a grid
    # spot on a narrow road. Bounded by the drawn trunk's radius (`_trunk_heights`).
    spawns_cleared = 0
    if len(trees):
        from mapcreator.core import street_trees as st

        near = ~_clear_of_spawns(trees.xy, st.TRUNK_PER_M * _trunk_heights(trees.height, street_fam), job, c, sec)
        if keep_trees is not None:
            near &= keep_trees
        spawns_cleared = int(near.sum())
        if spawns_cleared:
            keep_trees = ~near if keep_trees is None else keep_trees & ~near
    # Some of a Tasmanian town's garden trees are deciduous (`species.garden_trees`, an estimate). They're chosen by a
    # generator of their own, and `families` stays as it was for the other trees' draws, so no other tree changes.
    gardens, garden_rng = None, np.random.default_rng(_seed(job) ^ GARDEN_SEED)
    shown = families
    if isinstance(vmap, species.VegetationMap):
        gardens = generic & species.garden_trees(vmap.gardens(where), families, trees.height, garden_rng)
        shown = np.where(gardens, species.DECIDUOUS, families)
    if vmap is not None:
        credits = vmap.attributions or (region.vegetation_attribution,)  # SVTM's map names NVIS too, if it used it
        credits = tuple(a for a in credits if a is not None)  # none: New Zealand's trees, by height for want of a map
        vegetation = {"source": " + ".join(a.dataset for a in credits) or "none"}
    elif vegetation_note:
        whose = getattr(region.vegetation_attribution, "dataset", "land cover")
        vegetation = {"source": f"{whose} ({vegetation_note})"}
    else:
        vegetation = {"source": "none"}
    if vmap is not None:
        attributions.extend(credits)
        codes = vmap.codes(where)
        if keep_trees is not None:
            codes = codes[keep_trees]
        vegetation |= {"communities": len(vmap), "made_up_dropped": dropped,
                       f"capped_at_{species.OTHER_HEIGHT_M:.0f}m": capped,
                       "families": species.counts(shown if keep_trees is None else shown[keep_trees])}
        # Every tree's community code: the count by code is how to spot crowns the map calls treeless.
        work.write_json(STAGE, "vegetation.json", {**vegetation, "by_code": species.counts(codes)})
    narrowed = None
    if town_trees and trees.is_measured.any():
        # The mapped trees stand closer to the road than made-up ones may and are taller, and where they stand below it their
        # crowns are at the height of a car: each is drawn narrower, or left out, to keep the lanes clear.
        edge, station = scenery.edge_distance(trees.xy, xy, c["heading"], sec["half_left"], sec["half_right"])
        narrowed = (trees.is_measured, edge - scenery.LANE_CLEAR_M[1], c["z"][station] - ground)
    fx, trunk_r, folded, hanging = _tree_fx(trees, ground, frame, rng, out, families, keep=keep_trees,
                                   street_families=street_fam, street_rng=street_rng, gardens=gardens,
                                   garden_rng=garden_rng, settings=settings, narrowed=narrowed,
                                   north=getattr(region, "north", False))
    if hanging is not None:
        town_trees["over_the_road"] = int(hanging.sum())
        keep_trees = ~hanging if keep_trees is None else keep_trees & ~hanging
    stand = np.ones(len(trees), bool) if keep_trees is None else keep_trees
    if council.any():
        street_summary["placed"] = int((council & stand).sum())
        street_summary["cleared_by_side_roads"] = int((council & ~stand).sum())
        street_summary["by_family"] = species.counts(street_fam[council & stand])
    if street_summary is not None and "placed" in street_summary:
        log.info("street trees: %s", _street_line(street_summary))
    mapped_summary = {}
    if (as_mapped & stand).any():
        attributions.append(OSM_TREES)
        mapped_summary = {"trees": int((as_mapped & stand).sum()), "made_up_replaced": int(mapped_gone.sum()),
                          "by_family": species.counts(street_fam[as_mapped & stand])}
    # A map of OpenStreetMap's that says what kind each tree is (New Zealand's) is in the trees' list with what places them.
    kind_credits = [a for a in vmap.attributions if combined.share_alike(a)] if vmap is not None else []
    if (as_mapped & stand).any() or kind_credits:
        rest = ~as_mapped & ~council & ~trees.is_measured
        how = "made up within the mapped tree cover" if canopy is None else "where the heights show a crown"
        by_kind = [(rest & (families == f), [*tree_credits, *kind_credits], how, f) for f in np.unique(
            families[rest].astype(str))] if kind_credits else [(rest, tree_credits, how, None)]
        combined.write(out, "trees", [
            combined.Item(shapely.MultiPoint(trees.xy[mine & stand]), theirs, {"placed": how, "kind": kind})
            for mine, theirs, how, kind in (
                (as_mapped, [OSM_TREES], "where mapped, or along a mapped row", None),
                (council, council_credits, "as listed", None),
                (trees.is_measured, town_credits, "where the State has it", None), *by_kind)
            if (mine & stand).any()],
            region.to_lonlat())
    if keep_trees is not None:
        trees, ground = trees.subset(keep_trees), ground[keep_trees]
    edge, station = scenery.edge_distance(trees.xy, xy, c["heading"], sec["half_left"], sec["half_right"])
    colliders = scenery.trunk_colliders(trees.xy, ground, trunk_r, edge, c["s"][station], frame)
    meshes += colliders
    # Tree ferns under wet forest and rainforest (`core.ferns`), after everything else and from their own generator, so
    # every other tree is exactly as it would be without them. They keep clear of all that the trees do.
    beyond = scenery.CLEAR_OF_VERGE_M + ferns_core.ROAD_EXTRA_M
    blocked = [g for g in (road_clear.buffer(ferns_core.ROAD_EXTRA_M), side_roads_zone(base_mesh.VERGE_M + beyond),
                           junctions.zone(drive, c["s"], xy, beyond) if drive else None, ramps_zone, built, streets_zone,
                           race_area.buffer(beyond) if race_area is not None else None, rail_zone,
                           stops_zone.buffer(max(shrubs_core.CLUMP_M)) if stops_zone is not None else None)
               if g is not None]
    fern_summary, fern_colliders = _tree_ferns(
        region, settings, vmap, job, c, sec, trees.xy, on_ground, frame, out, attributions, kerbed, sight,
        blocked + ([stops_zone.buffer(ferns_core.CROWN_M)] if stops_zone is not None else []), fords=fords, water=water)
    meshes += fern_colliders
    # Heath, scrub and gorse bushes (`core.shrubs`) after those, in the same way: again no tree or fern moves.
    shrub_summary = _shrubs(region, settings, vmap, job, c, sec, trees.xy, on_ground, dem, frame, out, kerbed, sight,
                            blocked, fords=fords, water=water)
    colliders = colliders + fern_colliders
    # Vineyards, orchards and crops in rows (`core.farm_rows`), last and in the same way. The orchards' trees go in the
    # list here; the rest is only planned, and the track stage builds it on the finished ground.
    farm_blocked = [g for g in (
        centre.buffer(half + farm_rows.ROAD_CLEAR_M), side_roads_zone(farm_rows.ROAD_CLEAR_M),
        junctions.zone(drive, c["s"], xy, FARM_DRIVE_CLEAR_M) if drive else None, ramps_zone, built, streets_zone,
        race_area.buffer(farm_rows.ROAD_CLEAR_M) if race_area is not None else None, stops_zone,
        rail_zone, bases) if g is not None]
    farm_summary, orchard_colliders = _farm_rows(farmed, region, job, c, sec, trees.xy, on_ground, frame, out, attributions,
                                                 sight, farm_blocked, fords=fords, settings=settings)
    if farm_summary and own_rows:
        farm_summary["crowns_replaced"] = own_rows
    meshes += orchard_colliders
    colliders = colliders + orchard_colliders
    # Car parks (`core.car_parks`): the bays, planned in the same way once every tree, pole and tower stands.
    parked_blocked = [g for g in (
        building_clear, side_roads_zone(scenery.BUILDING_CLEAR_M),
        junctions.zone(drive, c["s"], xy, FARM_DRIVE_CLEAR_M) if drive else None, ramps_zone, stops_zone, rail_zone, bases,
        *(b.poly for b in records if b.kind != buildings_core.CANOPY),
        *(canopies.forecourts(stations, records) if stations else ())) if g is not None] if parks or pitches or plays else []
    car_park_summary = _car_parks(parks, xy, trees.xy, out, attributions, sight, parked_blocked) | _house_cars(
        section_stage.house_drives(work), xy, out, sight)
    sports_summary = _sports_grounds(pitches, out, attributions, parked_blocked)
    # The playgrounds' equipment keeps off the paths, courts and fences in them too, and every tree and bench that stands
    # there.
    playground_summary = _playgrounds(plays, out, attributions, parked_blocked + streets + [p.shape for p in pitches]
                                      + [line.buffer(FENCE_CLEAR_M) for line in fenced],
                                      np.vstack([trees.xy, _benches(region, settings, plays)]))
    damp_summary = _damp_road(region, settings, vmap, job, work, c, trees, ground, dem.sample, tunnel_plan, out,
                              attributions)
    textures = {"walls": out / "walls.png"}
    sprites.weatherboard().save(textures["walls"])
    materials = {"walls": Material("walls", "walls")}
    for name in buildings_core.materials_used(meshes):
        textures[name] = out / f"{name}.png"
        keep_right.drawn(region, name, buildings_core.texture(name), canopies.PATCHES).save(textures[name])
        materials[name] = Material(name, name, properties=buildings_core.MATERIAL_PROPS.get(name))
    for name in sorted({m.material for m in power_meshes + landmark_meshes}):
        materials[name] = landmarks.material(name)
        textures[name] = out / f"{name}.png"
        landmarks.texture(name).save(textures[name])
    for name in sorted({m.material for m in country_meshes}):
        materials[name] = far_ground.material(name)
        if name in far_ground.DRAWN:
            textures[name] = out / f"{name}.png"
            far_ground.texture(name).save(textures[name])

    scene = Scene(frame=frame, meshes=meshes, materials=materials, textures={k: str(v) for k, v in textures.items()})
    scene.save(out)
    work.write_json(STAGE, "attributions.json", [asdict(a) for a in attributions])
    return {
        "trees": len(trees),
        "tree_source": source,
        **({"town_trees": town_trees} if town_trees else {}),
        "tree_fx_models": fx,
        "tree_fx_folded": folded,
        "vegetation": vegetation,
        **({"tree_ferns": fern_summary} if fern_summary else {}),
        **({"shrubs": shrub_summary} if shrub_summary else {}),
        **({"farm_rows": farm_summary} if farm_summary else {}),
        **({"car_parks": car_park_summary} if car_park_summary else {}),
        **({"sports_grounds": sports_summary} if sports_summary else {}),
        **({"playgrounds": playground_summary} if playground_summary else {}),
        **({"damp_road": damp_summary} if damp_summary else {}),
        **({"street_trees": street_summary} if street_summary is not None else {}),
        **({"mapped_trees": mapped_summary} if mapped_summary else {}),
        **({"kerb_ramps_cleared_of_trees": kerb_ramps_cleared} if kerb_ramps_cleared else {}),
        **({"spawns_cleared_of_trees": spawns_cleared} if spawns_cleared else {}),
        **({"pram_ramps_cleared_of_trees": pram_cleared} if pram_cleared else {}),
        **({"bus_stops_cleared_of_trees": stops_cleared} if stops_cleared else {}),
        **({"walls_cleared_of_trees": walls_cleared} if walls_cleared else {}),
        **({"railways_cleared_of_trees": rail_cleared} if rail_cleared else {}),
        **({"yards_cleared_of_trees": yards_cleared} if yards_cleared else {}),
        "trunk_colliders": sum(len(m.positions) for m in colliders) // (2 * scenery.TRUNK_SIDES),
        "trunk_collider_meshes": len(colliders),
        "buildings": len(footprints) if keep_buildings is None else int(keep_buildings.sum()),
        "buildings_source": buildings_note or "ok",
        **({"building_models": building_summary} if building_summary else {}),
        "power": power_summary,
        **({"landmarks": landmark_summary} if landmark_summary else {}),
        "far_ground": country_summary,
        "meshes": len(meshes),
        "vertices": int(sum(len(m.positions) for m in meshes)),
        "triangles": int(sum(len(m.triangles) for m in meshes)),
    } | ({"junctions": {"found": len(found), "side_roads_cleared_of": cleared}} if cleared is not None else {}) | (
        {"driveways": driveways_cleared} if driveways_cleared is not None else {}) | (
        {"track_sight_lines_cleared_of_trees": sight_cleared} if sight_cleared else {}) | (
        {"ford_trees_left_out": ford_cleared} if ford_cleared else {}) | (
        {"water_trees": {"moved_to_bank": water_moved, "left_out": water_left_out}} if water_moved or water_left_out
        else {}) | (
        {"race_track_cleared_of": race_cleared} if race_cleared else {})


STREET_CLEAR_M = 0.5
PLATFORM_CLEAR_M = 1.0
FENCE_CLEAR_M = 0.7  # a tree from a mapped fence, wall or hedge
RACE_OVERLAP_M2 = 1.0  # an ordinary building over a race track's own things by more than this is left out
SPAWN_CLEAR_M = 3.3  # a trunk's edge at least this from every spawn: the validator's 3 m, and slack


def _clear_of_spawns(xy: np.ndarray, radius: np.ndarray, job: Job, c, sec) -> np.ndarray:
    """Whether each trunk (centre `xy`, radius `radius`) stands SPAWN_CLEAR_M or more from every spawn of every
    layout (`layout.spawn_xy`), as the validator measures it: the collider's corners to the spawns' positions."""
    from scipy.spatial import cKDTree

    spots = _spawn_xy(job, c, sec)
    if not len(xy) or not len(spots):
        return np.ones(len(xy), bool)
    gap, _ = cKDTree(spots).query(np.asarray(xy, float))
    return gap - np.asarray(radius, float) >= SPAWN_CLEAR_M


def _spawn_xy(job: Job, c, sec) -> np.ndarray:
    """Every spawn of every layout (`layout.spawn_xy`), as (east, north) in the region's CRS."""
    from mapcreator.core.layout import GATE_FROM_END_M, RoadModel, layouts_for, spawn_xy

    n = len(c["s"])
    zero = np.zeros(n)
    spots = []
    for lay in layouts_for(job.layouts.value):
        road = RoadModel.from_arrays(c["s"], c["xy"], zero, c["heading"], c["curvature"], zero, sec["half_left"],
                                     sec["half_right"], zero, zero, lay.reverse)
        spots.append(spawn_xy(road))
        if road.closed and road.start_m != GATE_FROM_END_M:  # a race track keeps its line there, bend or not
            road.start_m = GATE_FROM_END_M
            spots.append(spawn_xy(road))
    return np.vstack(spots)


def _with(zone, extra):
    """Two zones as one, either of them None."""
    if zone is None or extra is None:
        return extra if zone is None else zone
    return shapely.union(zone, extra)


GARDEN_SEED = 0x6A4DE  # the deciduous garden trees' own generator: `_seed(job)` xor this
STREET_SEED = 0x57EE7  # the street trees' own generator: `_seed(job)` xor this
BESIDE_M = 50.0  # round a car park or a sports ground: past the furthest of its bays, posts and nets
PLAYGROUND_CLEAR_M = 1.2  # a swing or a slide from a tree or a bench
STREET_BUILDING_CLEAR_M = 0.5  # a street tree is left out within this of a building chosen (generic trees keep 3 m)
STREET_WIDTHS = (0.85, 1.15)  # a street tree's own width against others of its look


def _at_buildings(xy: np.ndarray, footprints: list) -> np.ndarray:
    """Whether each of some trees' places is within STREET_BUILDING_CLEAR_M of a building. Only the buildings a tree is
    at are drawn round and joined: with all of a town's, that took two seconds."""
    at = shapely.STRtree(footprints).query(shapely.points(xy), "dwithin", 2 * STREET_BUILDING_CLEAR_M)[1]
    near = shapely.union_all([footprints[k].buffer(STREET_BUILDING_CLEAR_M) for k in np.unique(at).tolist()])
    shapely.prepare(near)
    return shapely.contains_xy(near, xy[:, 0], xy[:, 1])


def _standard_paths(work: WorkDir, kerbed) -> bool:
    """Whether every footpath on the road has a standard width: the section stage found no land parcel's edge."""
    if kerbed is None or not (work.root / section_stage.STAGE / section_stage.KERBS).exists():
        return False
    found = work.read_json(section_stage.STAGE, section_stage.KERBS).get("footpath_source_m")
    return found is not None and not found["parcels"]


def _mapped_trees(region, settings: Settings, trees: scenery.Trees, vmap, c, road_clear, footprints: list, water):
    """The region's mapped trees and rows of trees (`core.mapped_trees`): `trees` with those added at the end; each tree's
    family (None for the others), or None where there are none; and which of the trees they stand in place of."""
    from scipy.spatial import cKDTree

    if getattr(region, "mapped_trees", None) is None:
        return trees, None, None
    xy, line = c["xy"], shapely.LineString(c["xy"])
    reach_zone = line.buffer(scenery.TREE_REACH_M)
    try:
        found = region.mapped_trees(reach_zone.bounds, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("mapped trees unavailable (%s: %s)", type(e).__name__, e)
        return trees, None, None

    def kind_at(points: np.ndarray) -> np.ndarray:
        """The vegetation map's, and a street tree in a town (the kerbs' rule for one: `kerbs.TOWN_BUILDINGS`)."""
        kinds = (vmap.families(points, np.full(len(points), mapped_core.HEIGHT_GUESS_M)) if vmap is not None
                 else np.full(len(points), species.DRY_SMOOTH, dtype=object))
        if len(footprints) < kerbs_core.TOWN_BUILDINGS or not len(points):
            return kinds
        houses = cKDTree(shapely.get_coordinates(shapely.centroid(footprints)))
        count = houses.query_ball_point(points, kerbs_core.TOWN_RADIUS_M, return_length=True)
        return np.where(count >= kerbs_core.TOWN_BUILDINGS, getattr(vmap, "street", species.STREET), kinds)

    new = mapped_core.planted(found, kind_at, reach_zone, line.buffer(mapped_core.NEAR_M))
    if not len(new):
        return trees, None, None
    new.xy, keep = mapped_core.off_the_road(new.xy, road_clear)
    if footprints:
        keep &= ~_at_buildings(new.xy, footprints)
    if water is not None:
        new.xy, dry = water_core.onto_banks(water, new.xy, xy)
        keep &= dry
    if trees.is_measured.any():  # the State's own map has the trees there, each with its height
        keep &= cKDTree(trees.xy[trees.is_measured]).query(new.xy)[0] > scenery.MAPPED_M
    new = new.subset(keep)
    if not len(new):
        return trees, None, None
    family = np.empty(len(trees) + len(new), dtype=object)
    family[len(trees):] = new.family
    gone = np.r_[mapped_core.replaced(trees.xy, new.xy), np.zeros(len(new), bool)]
    return scenery.Trees(np.vstack([trees.xy, new.xy]), np.r_[trees.height, new.height],
                         np.r_[trees.is_measured, np.zeros(len(new), bool)]), family, gone


def _trunk_heights(height: np.ndarray, families: np.ndarray | None) -> np.ndarray:
    """Each tree's height, by which its trunk's radius is bounded (`street_trees.TRUNK_PER_M` for each metre). A date palm or
    a fig is thicker in the trunk than other trees of its height, so it stands clear as a taller one does. `families`: None
    for the trees that aren't drawn as a named kind."""
    from mapcreator.core import street_trees as st

    if families is None:
        return height
    trunks = treefx.street_trunks(families, height, STREET_WIDTHS[1])
    return np.maximum(height, np.minimum(trunks / st.TRUNK_PER_M, st.MAX_HEIGHT_M))


def _street_trees(region, settings: Settings, trees: scenery.Trees, c, sec, kerbed, road_clear, footprints: list,
                  real_crowns, attributions: list, rng: np.random.Generator, standard_paths: bool = False):
    """The council's street trees beside its own kerbs (`core.street_trees`): `trees` with the council's added at the
    end; each tree's street family (None for the generic ones), or None where no council tree is placed; which trees the
    council's replace (the generic ones in the reserve), or None; and a summary, or None for a road outside the
    council's area or without kerbs. Without the data (no mirror, or one without trees) nothing changes, with a log
    line and no warning. `rng` is the street trees' own. `standard_paths`: no land parcel gave a footpath its back edge
    on this road, so beside a kerb that isn't the council's own line either, a tree's place is the kerb's
    (`street_trees.place`'s `assumed`). `real_crowns`: whether `trees` are real ones at their own heights, one answer for
    them all or one each."""
    from mapcreator.core import street_trees as st
    from mapcreator.providers.councils import kerb_lines as kl
    from mapcreator.providers.councils import street_trees as stp

    source = getattr(region, "street_trees", None)
    if source is None or kerbed is None:
        return trees, None, None, None
    xy, heading = c["xy"], c["heading"]
    on = (kerbed.k["L"] > 0.5) | (kerbed.k["R"] > 0.5)
    boxes = kerbs_core.stretch_boxes(xy, on)
    epsg = getattr(region, "epsg", stp.EPSG)
    councils = {k for b in boxes for k in stp.areas_for(b, epsg)}
    if not boxes:
        # No kerbed town road (on the mainland, none without building footprints: no OSM index), so no council trees.
        log.info("street trees: none placed (no kerbed town road on the route); trees as before")
        return trees, None, None, None
    if not councils:
        return trees, None, None, None  # outside every council's area: nothing to say
    own = {stp.OWN_KERBS[k] for k in councils if k in stp.OWN_KERBS}
    try:
        data = source(boxes, settings)
        lines = (region.kerb_lines(boxes, settings)
                 if data is not None and own and getattr(region, "kerb_lines", None) is not None else None)
    except Exception as e:  # noqa: BLE001 - any source failure costs the street trees, not the track
        log.info("street trees unavailable (%s: %s); trees as before", type(e).__name__, e)
        return trees, None, None, {"source": "unavailable"}
    if data is None:
        log.info("street trees: none (no kerb lines mirror configured, or it holds no trees); trees as before")
        return trees, None, None, {"source": "not_configured"}
    # Beside the council's own kerb lines where it publishes them (Hobart), else where its trees are (`covered_near`).
    council_kerbs = [ln for src, kind, ln in (lines.lines if lines is not None else ())
                     if src in own and kind in kl.OWN_KERBS]
    sides = st.covered(c["s"], xy, heading, kerbed, council_kerbs)
    assumed = None
    if any(k not in stp.OWN_KERBS for k in data.sources):
        near = st.covered_near(xy, kerbed, data.xy)
        if standard_paths:
            assumed = {side: near[side] & ~sides[side] for side in "LR"}
        sides = {side: sides[side] | near[side] for side in "LR"}
    step = float(c["s"][1] - c["s"][0]) if len(c["s"]) > 1 else 1.0
    summary = {"source": " + ".join(a.dataset for a in data.attributions()) or "none here",
               "in_boxes": len(data),
               "covered_m": {side: round(float(sides[side].sum() * step), 1) for side in "LR"}}
    if not len(data) or not (sides["L"].any() or sides["R"].any()):
        log.info("street trees: none placed (%d in the boxes, no kerb of the council's own beside the road); trees as "
                 "before", len(data))
        return trees, None, None, summary
    fam = np.array([species.street_look(s) for s in data.species], dtype=object)
    # Height: the layer's, else the crown the tree replaces (canopy model), else its family's range.
    height = data.height.copy()
    from_layer = np.isfinite(height)
    real = np.broadcast_to(real_crowns, len(trees))
    crown = st.crown_heights(data.xy, trees.xy[real], trees.height[real])
    from_crown = ~from_layer & np.isfinite(crown)
    height = np.where(from_layer, height, crown)
    drawn = ~np.isfinite(height)
    if drawn.any():
        height[drawn] = species.made_up_heights(fam[drawn], rng)
    height = np.clip(height, st.MIN_HEIGHT_M, st.MAX_HEIGHT_M)
    verge_m = max((stp.VERGES_M.get(k, 0.0) for k in data.sources), default=0.0)
    if verge_m:
        kerbed = st.on_verges(kerbed)
        road_clear, _ = kerbs_core.clear_zones(xy, heading, sec["half_left"], sec["half_right"], kerbed,
                                               base_mesh.VERGE_M + scenery.CLEAR_OF_VERGE_M, 0.0)
    placed = st.place(data.xy, _trunk_heights(height, fam), xy, heading, sec["half_left"], sec["half_right"], kerbed,
                      sides, assumed, verge_m)
    ok = np.ones(len(placed.index), bool)
    if len(ok):
        shapely.prepare(road_clear)
        ok &= ~shapely.contains_xy(road_clear, placed.xy[:, 0], placed.xy[:, 1])
    clear = int((~ok).sum())
    if footprints and ok.any():
        ok &= ~_at_buildings(placed.xy, footprints)
    idx = placed.index[ok]
    where = st.zone(xy, heading, sec["half_left"], sec["half_right"], kerbed, sides, verge_m)
    if verge_m:
        where = where.union(st.paving(xy, heading, sec["half_left"], sec["half_right"], kerbed))
    gone = st.replaced(trees.xy, where, data.xy[idx])
    out = scenery.Trees(np.vstack([trees.xy, placed.xy[ok]]), np.r_[trees.height, height[idx]],
                        None if trees.measured is None else np.r_[trees.measured, np.zeros(len(idx), bool)])
    street_fam = np.empty(len(out), dtype=object)
    street_fam[len(trees):] = fam[idx]
    replaced = np.r_[gone, np.zeros(len(idx), bool)]
    if len(idx):
        attributions.extend(data.attributions())
    sp = data.species[idx]
    summary |= {
        "placed": len(idx), "by_family": species.counts(fam[idx]), "cleared_by_side_roads": 0,
        "beside_its_kerbs": len(placed.index) + placed.left_out["too_far_to_move"],
        "replaced": int(gone.sum()),
        "by_species": species.counts(np.where(sp == None, "unknown", sp)),  # noqa: E711
        "height_from": {"layer": int(from_layer[idx].sum()), "canopy model": int(from_crown[idx].sum()),
                        "species default": int(drawn[idx].sum())},
        "height_m": kerbs_core._stats(height[idx]),
        "behind_kerb_m": kerbs_core._stats(placed.behind_m[ok]),
        "moved_m": kerbs_core._stats(placed.moved_m[ok]),
        "left_out": {**placed.left_out, "clear_zone": clear, "building": int(len(ok) - ok.sum() - clear)},
    }
    return out, (street_fam if len(idx) else None), (replaced if gone.any() else None), summary


OVERHANG_M = 25.0  # no crown reaches further than this from its trunk
TOWN_SEED = 0x704E  # the mapped town trees' own generator: `_seed(job)` xor this


def _town_trees(region, settings: Settings, trees: scenery.Trees, xy: np.ndarray, tree_region, built,
                attributions: list, rng: np.random.Generator) -> tuple[scenery.Trees, dict | None]:
    """`trees` with the state's mapped ones in place of the made-up ones where it has mapped them (`Region.town_trees`,
    `scenery.with_mapped`), kept clear of the road and out of buildings as every tree is; and a summary, or None where
    the road is out of their reach. A source that fails leaves `trees` as they were. `rng` is their own."""
    if getattr(region, "town_trees", None) is None:
        return trees, None
    try:
        found = region.town_trees(xy, scenery.TREE_REACH_M, settings)
    except Exception as e:  # noqa: BLE001 - any source failure costs the mapped trees, not the track
        log.warning("mapped town trees unavailable (%s: %s); trees from tree cover alone", type(e).__name__, e)
        return trees, {"source": "unavailable"}
    if found is None:
        return trees, None
    mapped, credit = found
    shapely.prepare(tree_region)
    mapped = mapped.subset(shapely.contains_xy(tree_region, mapped.xy[:, 0], mapped.xy[:, 1]))
    if built is not None and len(mapped):
        shapely.prepare(built)
        mapped = mapped.subset(~shapely.contains_xy(built, mapped.xy[:, 0], mapped.xy[:, 1]))
    if not len(mapped):
        return trees, None
    out, filled = scenery.with_mapped(trees, mapped, rng)
    attributions.append(credit)
    left = len(out) - len(mapped)
    near = scenery.as_a_forest(out, xy, rng)
    out = out.subset(near)
    summary = {"source": credit.dataset, "placed": len(mapped), "in_closed_canopy": int(mapped.closed.sum()),
               "made_up_among_them": filled, "made_up_beyond_them": left - filled,
               "made_up_replaced": len(trees) - left, "thinned": int((~near).sum()), "height_m": kerbs_core._stats(mapped.height)}
    log.info("mapped town trees: %s", json.dumps(summary))
    return out, summary


def _street_line(s: dict) -> str:
    """The street trees' summary in one log line."""
    if "placed" not in s:
        return json.dumps(s)
    lo = ", ".join(f"{k} {v}" for k, v in s["left_out"].items() if v) or "none"
    return (f"{s['placed']} placed of {s['beside_its_kerbs']} beside the council's own kerbs (covered L "
            f"{s['covered_m']['L']} m / R {s['covered_m']['R']} m), {s['replaced']} generic trees replaced; heights "
            f"from {s['height_from']}; families {s['by_family']}; left out: {lo}")


def _power(region, settings: Settings, xy: np.ndarray, half: float, dem, frame, out,
           attributions: list, c, sec, blocked=None) -> tuple[list, dict]:
    """Towers or poles and wires for the region's mapped power lines near the road. Lines from an ODbL source
    are written to power.geojson, which ships with the track. No support stands on `blocked` (side roads)."""
    geo = out / "power.geojson"
    geo.unlink(missing_ok=True)
    if region.power is None:
        return [], {"source": "none"}
    source = f"{region.power_attribution.dataset}, {region.power_attribution.holder}"
    reach_m = reach.POWER_M  # supports stand on the terrain mesh, past the trees
    bbox = shapely.LineString(xy).buffer(reach_m).bounds
    try:
        lines = region.power(bbox, settings)
    except Exception as e:  # noqa: BLE001 - any source failure costs the power lines, not the track
        log.warning("power lines unavailable (%s: %s); building without them", type(e).__name__, e)
        return [], {"source": f"{source} (unavailable)"}
    p = power.plan(lines, xy, half, reach_m=reach_m, blocked=blocked)
    sxy = np.array([s.xy for s in p.supports]).reshape(-1, 2)
    edge, station = scenery.edge_distance(sxy, xy, c["heading"], sec["half_left"], sec["half_right"])
    s_m = c["s"][station] if len(sxy) else np.zeros(0)
    near_grid = (s_m < power.GRID_ZONE_M) | (s_m > float(c["s"][-1]) - power.GRID_ZONE_M)
    built, info = power.meshes(p, dem.sample, frame, edge, near_grid, scenery.road_heights(xy, c["z"], half))
    if p.spans:
        attributions.append(region.power_attribution)
        if region.power_attribution.licence.startswith("ODbL"):
            work_json = power.geojson(p, region.to_lonlat(), "ODbL-1.0", region.power_attribution.line())
            geo.write_text(json.dumps(work_json), encoding="utf-8")
    return built, {"source": source, **p.summary(), **info}


LANDMARKS = "landmarks.json"  # written where the track has any: each one's place and size, and which are estimates
LANDMARK_CLEAR_M = 2.0  # no tree's trunk this near a landmark's base


def _solar_share(region, xy: np.ndarray) -> float:
    """How many of the houses here have solar panels, by the state most of the route is in."""
    lonlat = region.to_lonlat().transform(xy[::50, 0], xy[::50, 1])
    return roof_panels.share(police_car.jurisdiction_for(region, list(zip(*lonlat))))


def _building_credits(b: buildings_core.Building, region) -> list:
    own = buildings_core.credits({b.source}, region)
    return own + [OSM_BUILDING_HEIGHTS] * (b.osm and OSM_BUILDINGS not in own)


def _combined_buildings(records: list, region) -> list[combined.Item]:
    """The buildings chosen, for the track's combined data (`core.combined`)."""
    def m(v):
        return None if v is None else round(float(v), 1)

    return [combined.Item(b.poly, _building_credits(b, region),
                          {"kind": b.kind, "levels": b.levels, "height_m": m(b.height), "eave_m": m(b.eave),
                           "roof": b.roof}) for b in records]


def _combined_landmarks(found: list, outlines: dict, region) -> list[combined.Item]:
    """The landmarks planned, for the track's combined data: sizes no source gave left out. `outlines`: the buildings by
    their footprints, for the credit of the one whose outline a landmark took."""
    credits = getattr(region, "landmarks_attributions", {})
    items = []
    for a in found:
        by = [credits[s] for s in sorted({a.source} | a.also) if s in credits]
        stands_in = outlines.get(shapely.to_wkb(a.footprint)) if a.footprint is not None else None
        if stands_in is not None:
            by += _building_credits(stands_in, region)
        sizes = {f"{k}_m": round(float(getattr(a, k)), 1) for k in ("height", "diameter", "hub", "rotor")
                 if getattr(a, k) and k not in a.estimated | a.published}
        items.append(combined.Item(shapely.Point(a.xy), by, {"kind": a.kind, "name": a.name, "style": a.style, **sizes}))
    return items


@dataclass
class Country:
    """The country past the track's own ground (`core.far_ground`)."""
    far: far_ground.FarGround
    ground: Callable  # the elevation all the way out: the track's own, and the far model past it


def _landmarks(region, settings: Settings, job: Job, c, sec, dem, frame, out, attributions: list, blocked,
               records: list, country: Country | None) -> tuple[list, dict, list]:
    """The region's mapped silos, tanks, towers, turbines and the like (`core.landmarks`), those past the track's own
    ground standing on the `country` there (none without it): the meshes, a summary ({} where there are none), and the
    ones standing on the track's own ground."""
    (out / LANDMARKS).unlink(missing_ok=True)
    if getattr(region, "landmarks", None) is None:
        return [], {}, []
    xy = c["xy"]
    try:
        found = region.landmarks(shapely.LineString(xy).buffer(max(landmarks.VIEW_M.values())).bounds, settings)
    except Exception as e:  # noqa: BLE001 - any source failure costs the landmarks, not the track
        log.warning("silos, towers and turbines unavailable (%s: %s); building without them", type(e).__name__, e)
        return [], {"source": "unavailable"}, []
    found = landmarks.out_of_town(found, np.array([b.poly.centroid.coords[0] for b in records]).reshape(-1, 2),
                                  country.far.town if country is not None else None)
    found = landmarks.once(landmarks.complete(landmarks.adopt_footprints(found, records)))
    outlines = {shapely.to_wkb(b.poly): b for b in records}
    p = landmarks.plan(found, xy, reach.POWER_M,
                       lambda q: scenery.edge_distance(q, xy, c["heading"], sec["half_left"], sec["half_right"])[0],
                       blocked)
    if p.far:
        ok = (landmarks.seen(p.far, np.column_stack([xy, c["z"]]), country.ground) if country is not None
              else [False] * len(p.far))
        p.far, p.far_m = [a for a, k in zip(p.far, ok) if k], [m for m, k in zip(p.far_m, ok) if k]
    built = landmarks.build(p, dem.sample, country.far.height if country is not None else None, frame,
                            lambda q, r: _clear_of_spawns(q, r, job, c, sec))
    if not built.records:
        return [], {}, []
    credits = getattr(region, "landmarks_attributions", {})
    used = {r["source"] for r in built.records}
    attributions.extend(a for source, a in credits.items() if source in used)
    combined.write(out, "landmarks", _combined_landmarks(p.everything, outlines, region), region.to_lonlat())
    summary = landmarks.summary(p, built)
    (out / LANDMARKS).write_text(json.dumps({"note": landmarks.ATTRIBUTION_NOTE, **summary, "drawn": built.records},
                                            indent=1), encoding="utf-8")
    log.info("landmarks: %s", json.dumps(summary))
    return built.meshes, summary, p.near


def _canopy(region, settings: Settings, xy: np.ndarray):
    """The region's canopy model, read along the road; None where it has none, or none here: trees come from tree cover."""
    canopy = region.canopy(settings) if region.canopy else None
    if canopy is None:
        return None
    if not hasattr(canopy, "known"):  # a local file of the whole state
        canopy.load_corridor(xy, scenery.TREE_REACH_M + 10)
        return canopy
    try:
        canopy.load_corridor(xy, scenery.TREE_REACH_M + 10)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("canopy model unavailable (%s: %s); trees from tree cover", type(e).__name__, e)
        return None
    share = float(canopy.known(xy[:, 0], xy[:, 1]).mean())
    if share < CANOPY_KNOWN:
        log.warning("the canopy model has %.0f%% of the road; trees from tree cover", share * 100)
        return None
    return canopy


CANOPY_KNOWN = 0.97  # of the road, for a canopy model that has gaps to be used
FAR_GROUND = "far_ground.json"  # its summary: the validate stage warns of what was left out
HORIZON_CELLS = {"heights": 8, "cover": 32}  # past far_ground.OUT_M: the sources' own copies at 240 m and 320 m


def _far_heights(region, settings: Settings, overview: int) -> tuple:
    """The elevation model of the land past the track's own ground, and its credit (`regions.Region.far_heights`)."""
    if getattr(region, "far_heights", None) is not None:
        return region.far_heights(settings, region.epsg, overview)
    from mapcreator.providers.ga import dem_s

    return dem_s.GaDemS(settings.cache_dir, region.epsg, overview=overview), dem_s.ATTRIBUTION


def _far_country(region, settings: Settings, c, dem, frame, attributions: list) -> tuple[Country | None, list, dict]:
    """The country past the track's own ground (`core.far_ground`), its meshes and a summary. Where its elevation model
    can't be read the track ends at the edge of its own ground: (None, [], ...)."""
    xy = c["xy"]
    try:
        far, credit = _far_heights(region, settings, 0)
        far.load_corridor(xy, far_ground.OUT_M + far_ground.COARSE_M)
    except Exception as e:  # noqa: BLE001 - it costs the track its skyline, not the track
        log.warning("no country past the track's edge (%s: %s)", type(e).__name__, e)
        return None, [], {"source": "unavailable", "left_out_past_m": 0.0}
    cover = {}
    try:
        classes = worldcover.WorldCover(settings.cache_dir, region.epsg)
        classes.load_corridor(xy, far_ground.OUT_M + far_ground.COARSE_M)
        cover = {name: far_ground.mostly(classes.classes, k) for name, k in
                 (("trees", worldcover.TREE), ("town", worldcover.BUILT), ("water", worldcover.WATER))}
        attributions.append(worldcover.LAND_COVER)
    except Exception as e:  # noqa: BLE001 - it only colours the hills
        log.warning("WorldCover unavailable for the far ground (%s: %s); all open country", type(e).__name__, e)
    heights, horizon_m = far.sample, 0.0
    try:
        whole, _ = _far_heights(region, settings, HORIZON_CELLS["heights"])
        whole.load_corridor(xy, far_ground.HORIZON_M + 1000.0)
        heights = far_ground.past(xy, far_ground.OUT_M, far.sample, whole.sample)
        if cover:
            coarse = worldcover.WorldCover(settings.cache_dir, region.epsg, overview=HORIZON_CELLS["cover"])
            coarse.load_corridor(xy, far_ground.HORIZON_M + 1000.0)
            cover = {name: far_ground.past(xy, far_ground.OUT_M, cover[name],
                                           far_ground.mostly(coarse.classes, k, spread_m=300.0))
                     for name, k in (("trees", worldcover.TREE), ("town", worldcover.BUILT), ("water", worldcover.WATER))}
        horizon_m = far_ground.HORIZON_M
    except Exception as e:  # noqa: BLE001 - it costs the track the land past 8 km, not the track
        log.warning("no country past %.0f km (%s: %s)", far_ground.OUT_M / 1000, type(e).__name__, e)
    country = far_ground.plan(xy, heights, dem.sample, **cover, horizon_m=horizon_m)
    attributions.append(credit)

    def ground(e, n):
        own = np.asarray(dem.sample(e, n), float)
        return np.where(np.isfinite(own), own, far.sample(e, n))

    return Country(country, ground), far_ground.meshes(country, frame), {
        "source": credit.dataset, "reach_m": horizon_m or far_ground.OUT_M, "triangles": len(country.tri),
        "share": {m: round(float((country.kind == m).mean()), 3) for m in far_ground.MATERIALS}} | (
        {} if horizon_m else {"left_out_past_m": far_ground.OUT_M})


def _tree_fx(trees: scenery.Trees, ground: np.ndarray, frame, rng: np.random.Generator, out,
             families: np.ndarray | None = None, keep: np.ndarray | None = None,
             street_families: np.ndarray | None = None,
             street_rng: np.random.Generator | None = None, gardens: np.ndarray | None = None,
             garden_rng: np.random.Generator | None = None,
             settings: Settings | None = None, narrowed: tuple | None = None, north: bool = False
             ) -> tuple[list[str], np.ndarray, dict[str, str], np.ndarray | None]:
    """3D models for Tree FX and a placement for every tree: a model that suits its family (when the region
    has a vegetation map) and its height, scaled to it. A model few trees would draw folds into a similar one
    (`treefx.fold_rare`), and only the models some tree uses are written. Returns their names, each tree's
    trunk radius in metres as Tree FX draws it, which models folded into which, and which trees `narrowed` left out.

    Trees `keep` marks False (on a side road) are left out after every tree has had its draws, so the others keep
    the model, angle and width they'd have had; the trunk radii returned are the kept trees'.

    `street_families`: each street tree's family (None for the others). The street trees' models, angles and widths
    come from their own generator (`street_rng`), after the others', so the others' draws are as they'd be without
    them. `gardens`: the deciduous garden trees, whose models alone are drawn again, from `garden_rng`.

    `narrowed`: for each tree, whether its crown is kept out of the space over the road (`scenery.LANE_CLEAR_M`), its
    distance from that space, and the road's height above its base. One that would reach in is drawn narrower, or left out
    where CROWN_NARROWEST isn't narrow enough; None: no tree is looked at, and None is returned for those left out.

    `north`: whether the track is north of the equator, where some models are lighter."""
    fx = out / "treefx"
    if fx.exists():
        for old in fx.iterdir():
            old.unlink()
    fx.mkdir(exist_ok=True)
    every = list(treefx.MODEL_NAMES)
    n = len(trees)
    street = street_families != None if street_families is not None else np.zeros(n, bool)  # noqa: E711
    generic = ~street
    model = np.zeros(n, dtype=np.int64)
    if families is not None:
        model[generic] = treefx.assign_families(trees.height[generic], families[generic], every, rng)
    else:
        model[generic] = treefx.assign(trees.height[generic], every, rng)
    if gardens is not None and gardens.any():
        model[gardens] = treefx.assign_families(trees.height[gardens], np.full(int(gardens.sum()), species.DECIDUOUS,
                                                                                dtype=object), every, garden_rng)
    if street.any():
        model[street] = treefx.assign_families(trees.height[street], street_families[street], every, street_rng)
    model, folded = treefx.fold_rare(model, trees.height, every)
    angle, width = np.zeros(n), np.zeros(n)
    angle[generic] = rng.uniform(0, 360, int(generic.sum()))
    width[generic] = rng.uniform(0.85, 1.15, int(generic.sum()))
    if street.any():
        angle[street] = street_rng.uniform(0, 360, int(street.sum()))
        width[street] = street_rng.uniform(*STREET_WIDTHS, int(street.sum()))
    hanging = None
    if narrowed is not None:
        hanging, width = _off_the_lanes(trees.height, model, width, every, *narrowed)
        keep = ~hanging if keep is None else keep & ~hanging
    if keep is not None:
        trees, ground, model, angle, width = trees.subset(keep), ground[keep], model[keep], angle[keep], width[keep]
        street = street[keep]
        street_families = street_families[keep] if street_families is not None else None
        n = len(trees)
    used = sorted(set(model.tolist()))
    names = [every[i] for i in used]
    model = np.searchsorted(used, model).astype(np.int64)
    models = {name: drawn_once.tree(settings, name, north) for name in names}
    for name in names:
        (fx / f"{name}.bin").write_bytes(models[name].data)
    own_height = np.array([models[name].box[0] for name in names])
    size = np.clip(trees.height / own_height[model], *treefx.SIZE_CLIP) if n else np.zeros(0)
    trunk = np.array([models[name].trunk_radius for name in names])
    if street.any():  # as wide as its look, but never a trunk wider than the kerb's band has room for
        from mapcreator.core import street_trees as st

        wide = width[street] * treefx.street_width(street_families[street], size[street])
        most = st.TRUNK_PER_M * np.maximum(trees.height[street], st.MAX_HEIGHT_M) / (trunk[model[street]] * size[street])
        width[street] = np.minimum(wide, most)
    np.savez(fx / "placement.npz",
             pos=frame.to_ac(trees.xy[:, 0], trees.xy[:, 1], ground) if n else np.zeros((0, 3)),
             model=model, size=size, angle=angle, width=width, names=np.array(names),
             street=street)
    return names, trunk[model] * size * width, folded, hanging


def _off_the_lanes(height, model, width, names: list[str], checked, gap_m, road_above_m) -> tuple[np.ndarray, np.ndarray]:
    """`_tree_fx`'s `narrowed`: which trees are left out, and every tree's width."""
    out, width, models, boxes = np.zeros(len(height), bool), width.copy(), {}, {}
    for i in np.flatnonzero(checked & (gap_m < OVERHANG_M)):
        name = names[model[i]]
        if name not in models:
            models[name] = treefx.model(name)
            boxes[name] = models[name].box[0]
        size = float(np.clip(height[i] / boxes[name], *treefx.SIZE_CLIP))
        low = float(road_above_m[i])
        reach = treefx.reach_between(models[name], size, low, low + scenery.LANE_CLEAR_M[0]) * width[i]
        if reach <= gap_m[i]:
            continue
        share = max(gap_m[i], 0.0) / reach
        if share < scenery.CROWN_NARROWEST:
            out[i] = True
        else:
            width[i] *= share
    return out, width


FERN_SEED = 0xFE27  # the tree ferns' own generator: `_seed(job)` xor this


def _mapped_water(region, settings: Settings, xy: np.ndarray, dem):
    """The ground under the region's mapped water near the route, or None: the same as the mesh stage's."""
    if getattr(region, "waterways", None) is None:
        return None
    try:
        return water_core.outline(region.waterways(xy, reach.TERRAIN_M, settings),
                                  shapely.LineString(xy).buffer(reach.TERRAIN_M), dem.sample,
                                  coarse=not mesh_stage.cut_batters(dem))
    except Exception as e:  # noqa: BLE001 - scenery; the mesh stage draws none then either
        log.warning("trees not kept out of mapped water: %s: %s", type(e).__name__, e)
        return None


def _beside(shapes: list, blocked: list) -> shapely.Geometry:
    """All of `blocked` that's within BESIDE_M of one of `shapes`, joined: what can matter to what stands on them."""
    parts = shapely.get_parts(np.array(blocked, dtype=object))
    return shapely.union_all(parts[np.unique(shapely.STRtree(parts).query(shapes, "dwithin", BESIDE_M)[1])])


def _clear_of(area: shapely.Geometry, blocked: list) -> shapely.Geometry:
    """`area` less all of `blocked`. Only what touches it is taken: the houses near a city road go ten times further out
    than its ferns and bushes, and joining thousands of them took seconds."""
    parts = shapely.get_parts(np.array(blocked, dtype=object))
    shapely.prepare(area)
    return area.difference(shapely.union_all(parts[shapely.intersects(area, parts)]))


def _tree_ferns(region, settings: Settings, vmap, job: Job, c, sec, trees_xy: np.ndarray, ground, frame, out,
                attributions: list, kerbed, sight, blocked: list, fords=(), water=None) -> tuple[dict, list]:
    """Tree ferns added to the Tree FX list already written, with a collider for each trunk a car can reach: a summary
    ({} where none stand) and the colliders. `trees_xy`: the trees in the scene, for shade."""
    from mapcreator.core import street_trees as st

    ferns_file = out / FERNS
    ferns_file.unlink(missing_ok=True)
    xy = c["xy"]
    source = None
    if getattr(region, "understorey", None) is not None:
        try:
            source = region.understorey(xy, ferns_core.REACH_M + 10, settings)
        except Exception as e:  # noqa: BLE001 - it refines the trees' own map, which still says where ferns grow
            log.warning("tree ferns: the understorey map is unavailable (%s: %s); placed by the trees' map",
                        type(e).__name__, e)
    refined, source = source is not None, source if source is not None else vmap
    if source is None:
        return {}, []
    where = _clear_of(shapely.LineString(xy).buffer(ferns_core.REACH_M), blocked)
    rng = np.random.default_rng(_seed(job) ^ FERN_SEED)
    placed = ferns_core.place(where, source.ferns_per_ha, ground, trees_xy, xy, c["s"], rng)
    model = drawn_once.tree(settings, treefx.TREE_FERN)
    own, own_r = model.box[0], model.trunk_radius
    height = placed.trunk + own - treefx.FERN_TRUNK_M
    size = height / own
    # Tree FX scales the crown with the trunk; a tall fern's crown is no wider than a short one's, so `width` undoes it.
    width = placed.crown / size ** 0.8
    radius = own_r * size * width
    ok = _clear_of_spawns(placed.xy, radius, job, c, sec)
    if kerbed is not None:
        ok &= st.clear_of_ramps(placed.xy, np.maximum(height, radius / st.TRUNK_PER_M), xy, c["heading"],
                                sec["half_left"], sec["half_right"], kerbed)
    if sight is not None and len(placed):
        # A height whose crown reaches as far as a fern's: they're far wider for their height than a tree.
        reach_as = np.full(len(placed), ferns_core.CROWN_M * 1.25 / stub_closures.SIGHT_CROWN_PER_M)
        ok &= ~stub_closures.sight_blocked(sight, placed.xy, reach_as)
    ok &= ~gates_core.in_water(fords, c, sec, placed.xy, placed.z) & ~water_core.covered(water, placed.xy)
    placed, size, width, radius = placed.subset(ok), size[ok], width[ok], radius[ok]
    n = len(placed)
    if not n:
        return {}, []
    if refined:
        attributions.extend(a for a in source.attributions if a not in attributions)
    _add_to_list(out, model, frame.to_ac(placed.xy[:, 0], placed.xy[:, 1], placed.z), size,
                 rng.uniform(0, 360, n), width)
    edge, station = scenery.edge_distance(placed.xy, xy, c["heading"], sec["half_left"], sec["half_right"])
    colliders = scenery.trunk_colliders(placed.xy, placed.z, radius, edge, c["s"][station], frame, mesh=FERN_MESH)
    summary = {"placed": n, "per_km": round(n / max(float(c["s"][-1]) / 1000, 1e-6)),
               "source": source.attributions[0].dataset if source.attributions else "vegetation map",
               "colliders": sum(len(m.positions) for m in colliders) // (2 * scenery.TRUNK_SIDES)}
    work_note = {"note": list(ferns_core.NOTE), **summary}
    ferns_file.write_text(json.dumps(work_note, indent=1), encoding="utf-8")
    log.info("tree ferns: %s", json.dumps(summary))
    return summary, colliders


def _add_to_list(out, model: drawn_once.Tree, pos: np.ndarray, size: np.ndarray, angle: np.ndarray,
                 width: np.ndarray) -> None:
    """One more model and its plants at the end of the Tree FX list already written: the trees before them stay as they
    are."""
    fx = out / "treefx"
    p = dict(np.load(fx / "placement.npz"))
    names = p.pop("names").tolist()
    if model.name not in names:
        (fx / f"{model.name}.bin").write_bytes(model.data)
        names.append(model.name)
    add = {"pos": pos, "model": np.full(len(size), names.index(model.name)), "size": size, "angle": angle,
           "width": width, "street": np.zeros(len(size), bool)}
    np.savez(fx / "placement.npz", names=np.array(names), **{k: np.concatenate([p[k], add[k]]) for k in add})


DAMP = "damp.json"  # written where the road has any (`core.damp`): the track stage draws it


def _damp_road(region, settings: Settings, vmap, job: Job, work: WorkDir, c, trees, ground: np.ndarray, sample,
               tunnels: list, out, attributions: list) -> dict | None:
    """Where the road is damp under wet forest (`core.damp`), to `DAMP`; None where it isn't, or on a race track, whose
    owners keep its verges open. `ground`: the ground under each of the `trees`."""
    (out / DAMP).unlink(missing_ok=True)
    if race_track.venue(work) is not None:
        return None
    source, refined = vmap, None
    if getattr(region, "understorey", None) is not None:
        try:
            refined = region.understorey(c["xy"], damp_core.WET_REACH_M + 10, settings)
        except Exception as e:  # noqa: BLE001 - it refines the trees' own map, which still says where wet forest is
            log.warning("damp road: the understorey map is unavailable (%s: %s); placed by the trees' map",
                        type(e).__name__, e)
    source = refined if refined is not None else vmap
    if source is None:
        log.warning("damp road: none placed, as there's no vegetation map to say where wet forest is")
        return None
    mid = c["xy"][len(c["xy"]) // 2]
    lat = float(region.to_lonlat().transform(*mid)[1])
    roofed = np.zeros(len(c["s"]), bool)
    for t in tunnels_core.boxes(tunnels):
        roofed[t["rows"][0]:t["rows"][1] + 1] = True
    doc = damp_core.plan(c["s"], c["xy"], c["z"], source.wet_forest, trees.xy, ground + trees.height, trees.height,
                         sample, lat, closed=job.circuit, roofed=roofed)
    log.info("damp road: %s", json.dumps(doc))
    if not doc["runs"]:
        return {k: doc[k] for k in ("damp_m", "wet_forest_m")} if doc["wet_forest_m"] else None
    if refined is not None:
        attributions.extend(a for a in source.attributions if a not in attributions)
    (out / DAMP).write_text(json.dumps({"note": list(damp_core.NOTE), **doc}, indent=1), encoding="utf-8")
    return {k: doc[k] for k in ("damp_m", "wet_forest_m", "sun_in_forest")} | {"stretches": len(doc["runs"])}


SHRUB_SEED = 0x5C2B  # the bushes' own generator: `_seed(job)` xor this
SHRUBS = "shrubs.json"  # written where the track has any: its note goes in ATTRIBUTION.txt


def _shrub_cover(region, settings: Settings, vmap, xy: np.ndarray, dem):
    """How bushes cover the ground at points (`core.shrubs`): by TASVEG's communities, or on the mainland by the ground
    classes, and the bands they stand in; None without either map."""
    if isinstance(vmap, species.VegetationMap):
        return shrubs_core.from_communities(vmap), (shrubs_core.BESIDE,)
    if region.grass is None:
        return None
    bands = (shrubs_core.BESIDE,)
    try:
        gmap = region.grass(xy, shrubs_core.REACH_M + 10, settings, elevation=dem.sample)
        if getattr(gmap, "grown", None) is not None:  # it's measured, so they stand on the hills too
            bands = shrubs_core.HILLS
            gmap = region.grass(xy, bands[-1].reach[1] + 10, settings, elevation=dem.sample)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("bushes: the ground classes are unavailable (%s: %s); none placed", type(e).__name__, e)
        return None
    return (shrubs_core.from_ground(gmap, dem.sample), bands) if gmap is not None and len(gmap) else None


def _shrubs(region, settings: Settings, vmap, job: Job, c, sec, trees_xy: np.ndarray, ground, dem, frame, out, kerbed,
            sight, blocked: list, fords=(), water=None) -> dict:
    """Heath, scrub and gorse bushes added to the Tree FX list already written: a summary, {} where none stand. They
    have no colliders. The track stage stands them on the ground as built and drops those that touch a paddock fence:
    the mesh stage builds both while this stage runs."""
    note = out / SHRUBS
    note.unlink(missing_ok=True)
    xy = c["xy"]
    cover = _shrub_cover(region, settings, vmap, xy, dem)
    if cover is None:
        return {}
    cover, bands = cover
    line, rng, placed = shapely.LineString(xy), np.random.default_rng(_seed(job) ^ SHRUB_SEED), None
    for band in bands:
        where = line.buffer(band.reach[1])
        where = _clear_of(where.difference(line.buffer(band.reach[0])) if band.reach[0] else where, blocked)
        more = shrubs_core.place(where, cover, ground, trees_xy, xy, c["s"], rng, band)
        placed = more if placed is None else placed.joined(more)
    ok = _clear_of_spawns(placed.xy, placed.radius, job, c, sec)
    ok &= ~gates_core.in_water(fords, c, sec, placed.xy, placed.z) & ~water_core.covered(water, placed.xy)
    if kerbed is not None and len(placed):  # a kerbed town street has gardens and footpaths, whatever the map says
        beside, station = scenery.edge_distance(placed.xy, xy, c["heading"], sec["half_left"], sec["half_right"])
        ok &= ~((kerbed.k["L"] > 0.5) | (kerbed.k["R"] > 0.5))[station] | (beside > shrubs_core.REACH_M)
    if sight is not None and len(placed):
        ok &= ~stub_closures.sight_blocked(sight, placed.xy, placed.radius / stub_closures.SIGHT_CROWN_PER_M)
    placed = placed.subset(ok)
    if not len(placed):
        return {}
    angle = rng.uniform(0, 360, len(placed))
    pos = frame.to_ac(placed.xy[:, 0], placed.xy[:, 1], placed.z)
    counts = {}
    for k, name in ((shrubs_core.HEATH, treefx.HEATH_SHRUB), (shrubs_core.GORSE, treefx.GORSE_SHRUB),
                    (shrubs_core.BUSH, treefx.MANUKA_SHRUB)):
        mine = placed.model == k
        if not mine.any():
            continue
        model = drawn_once.tree(settings, name)
        height, half_w = model.box
        size = placed.height[mine] / height
        # Tree FX scales a bush's spread with its height; `width` undoes it.
        _add_to_list(out, model, pos[mine], size, angle[mine], placed.radius[mine] / (half_w * size))
        counts[name] = int(mine.sum())
    summary = {"placed": len(placed), "per_km": round(len(placed) / max(float(c["s"][-1]) / 1000, 1e-6)), **counts}
    note.write_text(json.dumps({"note": list(shrubs_core.NOTE), **summary}, indent=1), encoding="utf-8")
    log.info("bushes: %s", json.dumps(summary))
    return summary


FARM_SEED = 0xFA23  # the farm rows' own generator: `_seed(job)` xor this
FARM_ROWS = "farm_rows.json"  # written where the track has any: its note goes in ATTRIBUTION.txt
FARM_STRIPS = "farm_rows.npz"  # the vine, berry and crop rows as planned, for the track stage
FARM_DRIVE_CLEAR_M = 3.0
ORCHARD_MESH = f"{scenery.TRUNK_MESH}_O"


def _farms(region, settings: Settings, xy: np.ndarray):
    """The vineyards, orchards and crops beside the road (`farm_rows.FarmMap`), or None."""
    if getattr(region, "farms", None) is None:
        return None
    try:
        found = region.farms(xy, farm_rows.REACH_M + 10, settings)
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        log.warning("no vineyards, orchards or crops: land use unavailable (%s: %s)", type(e).__name__, e)
        return None
    return found if found is not None and found.farms else None


def _farm_rows(farmed, region, job: Job, c, sec, trees_xy: np.ndarray, ground, frame, out, attributions: list, sight,
               blocked: list, fords=(), settings: Settings | None = None) -> tuple[dict, list]:
    """The orchards' trees added to the Tree FX list already written, and the vine, berry and crop rows planned for the
    track stage (`FARM_STRIPS`): a summary, {} where there are none, and the trunks' colliders."""
    for name in (FARM_ROWS, FARM_STRIPS):
        (out / name).unlink(missing_ok=True)
    if farmed is None or not farm_rows.within_reach(farmed.farms, c["xy"]):
        return {}, []
    xy, off = c["xy"], shapely.unary_union(blocked)  # seconds in a town
    planned = farm_rows.strips(farmed.farms, xy, off, trees_xy)
    rng = np.random.default_rng(_seed(job) ^ FARM_SEED)
    placed = farm_rows.trees(farmed.farms, xy, c["s"], off, trees_xy, rng)
    z = np.asarray(ground(placed.xy[:, 0], placed.xy[:, 1]), float) if len(placed) else np.zeros(0)
    ok = np.isfinite(z)
    if len(placed):
        ok &= ~gates_core.in_water(fords, c, sec, placed.xy, z)
        if sight is not None:
            ok &= ~stub_closures.sight_blocked(sight, placed.xy, placed.height)
    placed, z = placed.subset(ok), z[ok]
    if not len(placed) and not any(len(r) for r in planned.values()):
        return {}, []
    farm_rows.save(out / FARM_STRIPS, planned)
    if any(f.credit is not None for f in farmed.farms):  # from more than one map (`farm_rows.Farm.credit`)
        combined.write(out, "farms", [combined.Item(f.polygon, (f.credit,), {"kind": f.kind}) for f in farmed.farms],
                       region.to_lonlat())
    colliders, counts = [], {}
    edge, station = scenery.edge_distance(placed.xy, xy, c["heading"], sec["half_left"], sec["half_right"])
    pos, angle = frame.to_ac(placed.xy[:, 0], placed.xy[:, 1], z), rng.uniform(0, 360, len(placed))
    radius = np.zeros(len(placed))
    for name in sorted({farm_rows.SPECS[k].model for k in placed.kind}):
        mine = np.array([farm_rows.SPECS[k].model == name for k in placed.kind])
        model = drawn_once.tree(settings, name)
        size = placed.height[mine] / model.box[0]
        _add_to_list(out, model, pos[mine], size, angle[mine], placed.width[mine])
        radius[mine] = model.trunk_radius * size * placed.width[mine]
        counts[name] = int(mine.sum())
    if len(placed):
        colliders = scenery.trunk_colliders(placed.xy, z, radius, edge, c["s"][station], frame, mesh=ORCHARD_MESH)
    attributions.extend(a for a in farmed.attributions if a not in attributions)
    summary = {"trees": len(placed), "tree_models": counts,
               "rows_km": {k: round(float(np.hypot(*(r.b - r.a).T).sum()) / 1000, 1) for k, r in planned.items()},
               "colliders": sum(len(m.positions) for m in colliders) // (2 * scenery.TRUNK_SIDES)}
    (out / FARM_ROWS).write_text(json.dumps({"note": list(farm_rows.NOTE), **summary}, indent=1), encoding="utf-8")
    log.info("farm rows: %s", json.dumps(summary))
    return summary, colliders


CAR_PARKS = "car_parks.npz"  # the bays as planned, for the track stage; written where the track has any
HOUSE_CARS = "house_cars.npz"  # and the cars on the houses' driveways (`core.house_drives`)


def _garage_doors(region, settings, xy: np.ndarray, drives: list, footprints: list) -> dict:
    """The garage doors where the driveways beside the route end at a building, mapped or made up (`core.garage_doors`)."""
    ends = garage_doors.made_up(drives)
    if getattr(region, "streets", None) is not None and footprints:
        try:
            ends += garage_doors.mapped(
                region.streets(shapely.LineString(xy).buffer(streets_core.REACH_M).bounds, settings))
        except Exception as e:  # noqa: BLE001 - scenery, not the road
            log.warning("driveways unavailable for the garage doors (%s: %s)", type(e).__name__, e)
    return garage_doors.fit(ends, footprints) if ends else {}


def _house_cars(drives: list, xy: np.ndarray, out, sight) -> dict:
    """The cars on the houses' made-up driveways, planned for the track stage (`HOUSE_CARS`): a summary, {} without any."""
    (out / HOUSE_CARS).unlink(missing_ok=True)
    cars = house_drives.parked(drives, xy)
    if sight is not None and len(cars):
        cars = cars.subset(~stub_closures.sight_blocked(sight, cars.xy, np.full(len(cars), parked_cars.TALLEST_M)))
    if not len(cars):
        return {}
    car_parks.save(out / HOUSE_CARS, cars)
    return {"house_cars": len(cars)}


SPORTS = "sports_grounds.npz"  # the sports grounds' posts, nets and lines, for the track stage


def _sports_grounds(pitches: list, out, attributions: list, blocked: list) -> dict:
    """The sports grounds' posts, nets and lines planned for the track stage (`SPORTS`): a summary, {} without any."""
    (out / SPORTS).unlink(missing_ok=True)
    if not pitches:
        return {}
    attributions.append(OSM_SPORTS)
    kit = sports_grounds.plan(pitches, _beside([p.shape for p in pitches], blocked))
    if len(kit):
        sports_grounds.save(out / SPORTS, kit)
    summary = {"by_sport": dict(Counter(p.sports[0] if p.sports else "" for p in pitches).most_common()),
               "by_ground": dict(Counter(p.ground for p in pitches).most_common())}
    log.info("sports grounds: %s", json.dumps(summary))
    return summary


PLAYGROUNDS = "playgrounds.npz"  # what stands in the playgrounds, for the track stage


def _benches(region, settings: Settings, plays: list) -> np.ndarray:
    """Where the benches, bins and the like are that are mapped by the playgrounds (`core.street_items`, which the mesh stage
    builds)."""
    found = []
    if plays and getattr(region, "street_items", None) is not None:
        try:
            found = region.street_items(tuple(shapely.total_bounds([p.shape for p in plays]).tolist()), settings)
        except Exception as e:  # noqa: BLE001 - scenery, not the road
            log.warning("benches unavailable for the playgrounds (%s: %s)", type(e).__name__, e)
    return np.array([i.xy for i in found], float).reshape(-1, 2)


def _playgrounds(plays: list, out, attributions: list, blocked: list, standing: np.ndarray) -> dict:
    """What's in the playgrounds planned for the track stage (`PLAYGROUNDS`), clear of what's `standing` there: a summary, {}
    without any."""
    (out / PLAYGROUNDS).unlink(missing_ok=True)
    if not plays:
        return {}
    attributions.append(OSM_PLAYGROUNDS)
    round_each = list(shapely.buffer(shapely.points(standing), PLAYGROUND_CLEAR_M))
    planned = playgrounds.plan(plays, _beside([p.shape for p in plays], blocked + round_each))
    if len(planned):
        playgrounds.save(out / PLAYGROUNDS, planned)
    summary = {"found": len(plays), "things": len(planned), "by_ground": dict(Counter(p.ground for p in plays).most_common())}
    log.info("playgrounds: %s", json.dumps(summary))
    return summary


def _car_parks(parks: list, xy: np.ndarray, trees_xy: np.ndarray, out, attributions: list, sight, blocked: list) -> dict:
    """The car parks' bays planned for the track stage (`CAR_PARKS`): a summary, {} where the track has no car park."""
    (out / CAR_PARKS).unlink(missing_ok=True)
    if not parks:
        return {}
    attributions.append(OSM_PARKING)
    planned = car_parks.plan(parks, xy, _beside([p.shape for p in parks], blocked), trees_xy)
    if sight is not None and len(planned):
        hidden = stub_closures.sight_blocked(sight, planned.xy, np.full(len(planned), parked_cars.TALLEST_M))
        planned.car[hidden] = -1
    if len(planned):
        car_parks.save(out / CAR_PARKS, planned)
    grounds = (car_parks.SEALED, car_parks.CONCRETE, car_parks.BARE, car_parks.GRASS)
    summary = {"car_parks": {k: sum(p.ground == k for p in parks) for k in grounds},
               "marked_bays": int(planned.marked.sum()), "cars": int((planned.car >= 0).sum())}
    log.info("car parks: %s", json.dumps(summary))
    return summary


FERNS = "ferns.json"  # written where the track has any: its note goes in ATTRIBUTION.txt
FERN_MESH = f"{scenery.TRUNK_MESH}_F"


def _attr(module: str):
    import importlib

    return importlib.import_module(module).ATTRIBUTION
