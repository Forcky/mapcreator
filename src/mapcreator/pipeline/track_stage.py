"""Stage 5: assemble the installable AC track folder (KN5s, AI lines, data and UI files) and zip it."""

from __future__ import annotations

import dataclasses
import datetime as dt
import itertools
import json
import logging
import shutil
import types
import zipfile
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator import __version__, buildinfo, cpus, memory
from mapcreator.config import Settings
from mapcreator.core import bridges as bridges_core
from mapcreator.core import (canopies, car_parks, cobbles, combined, house_drives, letterboxes, playgrounds, sports_grounds, street_items,
                             yard_fences)
from mapcreator.core import crossing_roads
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import pram_ramps as pram_core
from mapcreator.core import ramps as ramps_core
from mapcreator.core import roundabouts as rb_core
from mapcreator.core import keep_right, police_car
from mapcreator.core import platforms, rail_wires, railways, road_guide, road_survey, road_wear, roof_panels, shoulders
from mapcreator.core import section as sec_core
from mapcreator.core import gates as gates_core
from mapcreator.core import (centre_lines, damp, far_ground, farm_rows, ferns, grass_year, hold_lines, landmarks, marshal_flags, race, sprites,
                             tunnels)
from mapcreator.core import road_cameras
from mapcreator.core.mesh import RACE_ROAD
from mapcreator.core.race import crowd as race_crowd, rubber
from mapcreator.core import (ai_line, bus_stops, closures, crossing_roads, distance_signs, furniture, grass, grassfx, junctions, kn5,
                             lane_marks, online, package, parking, pit_boxes, rain, scenery, shrubs, sign_boards, signal_lines,
                             signals, signs, spectators, speed_humps, stage_boards, start_line, street_lights, street_trees,
                             school_zones, snow, stub_closures, stubs, textures, town_names, tram_wires, treefx, turn_over, validate)
from mapcreator.core.layout import (AI_DIRT_PACE, AI_END_SHORT_M, GATE_OUTSIDE_EDGE_M, Layout, RaceGrid, RoadModel,
                                    gate_distances, gate_ends, grid, layouts_for, leave_out_taken,
                                    logic_dummies, queue_m, spawn_xy)
from mapcreator.core.scene import Scene
from mapcreator.job import UNNAMED, Job, name_from_id
from mapcreator.pipeline import (drawn_once, joins, mesh_stage, profile_stage, race_track, route_stage, scenery_stage,
                                 section_stage, winter)
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import roads as osm_roads
from mapcreator.providers.venues import catalogue
from mapcreator.regions import job_region

log = logging.getLogger(__name__)

STAGE = "05_track"
SHARED = "shared"  # the KN5 with what a track's layouts have in common
STAGE_BOARDS = "stage_boards.json"  # each layout's stage boards (`core.stage_boards`): where each stands, or why not
STREET_LIGHTS = "street_lights.json"  # the street lights as placed (`core.street_lights`)
CAMERAS = "cameras.json"  # the replay cameras as placed (`core.road_cameras`); a race track's are with its items
WIDE_REACH_M = 25.0  # of the road's middle, for what a street light set back from the road may meet
# The bridges over the route, by mesh name: no street light stands under one.
OVER_THE_ROAD = (*validate.OVERHEAD_DECKS, crossing_roads.DECK_MESH)
START_LINE_PNG = "start_line.png"  # a circuit's painted line (`core.start_line`), read back the same way
SPECTATORS = "spectators.json"  # the made-up spectators beside the stage (`core.spectators`): where each group stands
START_GATE_WIDER_M = 30.0  # a race track's start/finish gate reaches this much further out for the pit lane, at most
STAGE_BOARDS_PNG = "stage_boards.png"  # their atlas, read back into the KN5s' textures
# Material values for the base surfaces follow a generator whose tracks pass an in-game load test.
MATERIAL_PROPS = {
    "road": {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.06, "ksSpecularEXP": 28.0},
    # A roundabout island's concrete kerb (`core.roundabouts`): the asphalt's values, a little less sheen. A town road's
    # kerb and its footpaths (`core.kerbs`: footpath_asphalt, footpath_concrete) take the same.
    "kerb": {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.04, "ksSpecularEXP": 20.0},
    "footpath": {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.04, "ksSpecularEXP": 20.0},
    # A pram ramp's TGSIs (`core.kerbs`): moulded plastic, a little more sheen than the concrete round them.
    "tgsi": {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.08, "ksSpecularEXP": 24.0},
    # Loose stone and fines: about as matte as the grass, a little less than the asphalt's sheen. road_plain,
    # gravel_narrow and dirt_narrow take their base material's values (the name before the underscore). Dirt has
    # less stone to catch the light than gravel.
    "gravel": {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.02, "ksSpecularEXP": 15.0},
    "dirt": {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.01, "ksSpecularEXP": 15.0},
    "grass": {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.005, "ksSpecularEXP": 18.0},
    "terrain": {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.005, "ksSpecularEXP": 18.0},
    "walls": {"ksAmbient": 0.4, "ksDiffuse": 0.6, "ksSpecular": 0.05, "ksSpecularEXP": 10.0},
    "roof": {"ksAmbient": 0.38, "ksDiffuse": 0.55, "ksSpecular": 0.2, "ksSpecularEXP": 20.0},
    "rail": {"ksAmbient": 0.4, "ksDiffuse": 0.55, "ksSpecular": 0.35, "ksSpecularEXP": 30.0},
    "water": {"ksAmbient": 0.25, "ksDiffuse": 0.35, "ksSpecular": 0.8, "ksSpecularEXP": 90.0},
    "power": {"ksAmbient": 0.4, "ksDiffuse": 0.55, "ksSpecular": 0.25, "ksSpecularEXP": 25.0},
    # The closure props (closure and closure_retro): the walls' values with no specular, which lit their black legend
    # in the headlights at night (`closures.KN5_PROPERTIES`).
    "closure": closures.KN5_PROPERTIES,
}
ALPHA_REF = 0.5
# Retroreflective materials and their ksDiffuse at night: the furniture's and the closure props'. The police cars'
# materials bring their own, with their KN5 values (`scene.Material.night_diffuse` and `.properties`).
NIGHT_DIFFUSE = {**furniture.NIGHT_DIFFUSE, **closures.NIGHT_DIFFUSE}
# The signs' faces, with a little light of their own at night (`furniture.SIGN_FACE_GLOW`).
SIGN_FACES = tuple(m.RETRO_MATERIAL for m in (furniture, signs, sign_boards, parking, signals, bus_stops, railways))


PREVIEW_REACH_M = 1500.0
PREVIEW_CELL_PX = 2  # raster cells per preview pixel


def _write_text(path, text: str, encoding: str = "ascii") -> None:
    """Write a shipped text file exactly as given. Its CRLFs stay CRLFs: without newline="", Windows would
    turn each into CR CR LF, and the files would differ from the ones the Linux worker writes."""
    path.write_text(text, encoding=encoding, newline="")


def _load_preview_ground(dem, xy: np.ndarray) -> None:
    """The ground the preview's hillshade shows, PREVIEW_REACH_M either side of the road: further out than the track's
    own, so it can need elevation no earlier stage fetched. Where the source won't give it, the hillshade ends where
    the track's ground does, which is cached: a picture's background never costs a track its build (21 Dec 2026: one
    HTTP 400 for a tile beside a Cairns road, at this last step, failed it)."""
    try:
        dem.load_corridor(xy, PREVIEW_REACH_M)
    except Exception as e:  # noqa: BLE001 - whatever the source's client raises
        log.warning("elevation beyond the track unavailable (%s); the preview shows less ground", type(e).__name__)
        dem.load_corridor(xy, profile_stage.CORRIDOR_M)


def _preview_raster(dem, frame, pframe, road_xy) -> tuple[np.ndarray, np.ndarray]:
    """Hillshade and fade mask over the preview window (north at the top)."""
    from scipy.spatial import cKDTree

    x0, x1, z0, z1 = pframe
    w, h = package.PREVIEW_SIZE[0] * PREVIEW_CELL_PX, package.PREVIEW_SIZE[1] * PREVIEW_CELL_PX
    xs = np.linspace(x0, x1, w)
    zs = np.linspace(z0, z1, h)
    gx, gz = np.meshgrid(xs, zs)
    ge, gn, _ = frame.from_ac(np.stack([gx, np.zeros_like(gx), gz], axis=-1))
    heights = dem.sample(ge, gn)
    cell = float(xs[1] - xs[0])
    d, _ = cKDTree(road_xy[::5]).query(np.column_stack([ge.ravel(), gn.ravel()]), workers=cpus.count())
    fade = np.clip((PREVIEW_REACH_M - 100 - d.reshape(gx.shape)) / 400.0, 0, 1)
    fade[~np.isfinite(heights)] = 0
    return package.hillshade(heights, cell), fade


def _dds(settings: Settings, name: str, fmt: str, src: str | None, cut_out: bool,
         uprights: tuple[float, float] | None = None) -> bytes:
    """One texture as it's embedded: the PNG `src`, or without one the procedural library's `name`. `uprights`: the part
    of a cut-out's height that shows upright bars (`textures.to_dds`)."""
    if src is None:
        return drawn_once.kept(settings, f"{name}_{fmt}.dds", lambda: textures.to_dds(textures.LIBRARY[name](), fmt))
    from PIL import Image

    with Image.open(src) as im:
        # A cut-out's clear pixels take its own colour at every size, as the trees' leaves do.
        return textures.to_dds(im, fmt, fill=sprites.solid_fill if cut_out else None, uprights=uprights)


def _materials_and_textures(settings: Settings, scenes: list[Scene]):
    """KN5 materials and embedded DDS textures for every material used by the scenes.

    A scene texture is either a PNG the scenery stage wrote, or a name from the
    procedural library. Alpha-tested materials get DXT5 and ksPerPixelAT;
    everything else gets DXT1 and ksPerPixel. The library's are drawn once for every track (`pipeline.drawn_once`),
    and as many at a time as there are CPUs: a country road's first build has 20 of them, a second each.
    """
    tex: dict[str, Future[bytes]] = {}
    mats: list[kn5.Kn5Material] = []
    index: dict[str, int] = {}
    with ThreadPoolExecutor(cpus.count()) as pool:
        for scene in scenes:
            for name, mat in scene.materials.items():
                if name in index:
                    continue
                alpha, blend = mat.kind == "alpha_test", mat.kind == "alpha_blend"
                tex_name = f"{mat.texture}.dds"
                if tex_name not in tex:
                    tex[tex_name] = pool.submit(_dds, settings, mat.texture, "DXT5" if alpha or blend else "DXT1",
                                                scene.textures.get(mat.texture), alpha, mat.uprights)
                props = dict(mat.properties or MATERIAL_PROPS.get(name, MATERIAL_PROPS.get(name.split("_")[0],
                                                                                           MATERIAL_PROPS["walls"])))
                props |= {"ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": ALPHA_REF if alpha else 0.0}
                if blend:
                    props["alpha"] = 1.0  # ksPerPixelAlpha's own: scales the texture's alpha
                index[name] = len(mats)
                shader = "ksPerPixelAT" if alpha else "ksPerPixelAlpha" if blend else "ksPerPixel"
                mats.append(kn5.Kn5Material(name=name, shader=shader, properties=props,
                                            textures={"txDiffuse": tex_name}, alpha_tested=alpha,
                                            blend=1 if blend else 0, depth_mode=0 if mat.depth_write else 1))
    return {name: made.result() for name, made in tex.items()}, mats, index


def _ai_humps(work: WorkDir, frame) -> list[tuple[float, float]]:
    """The speed humps the AI slows for (`ai_line.hump_paces`), in AC's x and z."""
    path = work.root / mesh_stage.STAGE / mesh_stage.SPEED_HUMPS
    if not path.exists():
        return []
    built = [r["xy"] for r in work.read_json(mesh_stage.STAGE, mesh_stage.SPEED_HUMPS)["drawn"] if "left_out" not in r]
    return [tuple(frame.to_ac(np.array([e]), np.array([n]), np.zeros(1))[0, [0, 2]].tolist()) for e, n in built]


def _tunnel_materials(meshes: list, mats: list[kn5.Kn5Material], index: dict[str, int]) -> None:
    """Give the meshes inside the route's tunnels copies of their materials, the same in all but name (`road_tunnel`), so
    Rain FX, which goes by material, leaves them dry (`core.rain`). In place; nothing changes on a track with no tunnel."""
    inside = set(tunnels.inside_meshes(m.name for m in meshes))
    for m in meshes:
        if m.name not in inside or rain.kind(m.material) == rain.DRY:
            continue
        name = m.material + rain.TUNNEL_SUFFIX
        if name not in index:
            index[name] = len(mats)
            mats.append(dataclasses.replace(mats[index[m.material]], name=name))
        m.material = name


def retro_materials(scenes: list[Scene], mats: list[kn5.Kn5Material]) -> dict[str, tuple[float, float]]:
    """Each material whose ksDiffuse changes at night: (at night, by day), for `package.ext_config_ini`. The
    furniture's and closures' by name (NIGHT_DIFFUSE); any other scene material that brings its own night value (the
    police cars')."""
    night = dict(NIGHT_DIFFUSE)
    for scene in scenes:
        night |= {name: m.night_diffuse for name, m in scene.materials.items() if m.night_diffuse is not None}
    return {m.name: (night[m.name], m.properties["ksDiffuse"]) for m in mats if m.name in night}


def _railway_notes(work: WorkDir) -> list[str]:
    """What's estimated of the railways and level crossings drawn (`core.railways`)."""
    path = work.root / mesh_stage.STAGE / mesh_stage.RAILWAYS
    if not path.exists():
        return []
    guessed = work.read_json(mesh_stage.STAGE, mesh_stage.RAILWAYS).get("estimated")
    return [railways.ATTRIBUTION_NOTE] + [railways.ESTIMATED_NOTE] * bool(guessed)


def _sign_notes(work: WorkDir) -> list[str]:
    """What's estimated of the signs with a town's name (`core.town_names`), with the towns ahead (`core.distance_signs`) and at school zones
    (`core.school_zones`), where there are any."""
    path = work.root / mesh_stage.STAGE / mesh_stage.SIGN_BOARDS
    stats = work.read_json(mesh_stage.STAGE, mesh_stage.SIGN_BOARDS) if path.exists() else {}
    return [m.ATTRIBUTION_NOTE for m, key in ((town_names, "made_up_names"), (distance_signs, "made_up_distances"),
                                           (school_zones, "school_zones"))
            if stats.get(key)]


def _survey_notes(work: WorkDir) -> list[str]:
    """What's surveyed and what's estimated of the barriers and lane widths a road authority's survey gave."""
    along = section_stage.road_survey(work)
    if along is None:
        return []
    return road_survey.notes(along)


def _attributions(region, work: WorkDir):
    from mapcreator.providers.base import Attribution

    out = list(region.attributions)
    for stage in (route_stage.STAGE, profile_stage.STAGE, section_stage.STAGE, scenery_stage.STAGE, mesh_stage.STAGE):
        path = work.root / stage / "attributions.json"
        if path.exists():
            for d in json.loads(path.read_text(encoding="utf-8")):
                a = Attribution(**d)
                if a in out:
                    continue
                # A stage that names the release it read ("Tasmania 2 m DEM (2026-08-07 release)") takes the place of
                # the region's undated line for the same source.
                undated = next((i for i, r in enumerate(out) if r in region.attributions
                                and a.dataset.startswith(r.dataset + " (")
                                and (a.holder, a.licence, a.licence_url, a.note)
                                == (r.holder, r.licence, r.licence_url, r.note)), None)
                if undated is None:
                    out.append(a)
                else:
                    out[undated] = a
    return out


def _title(runs: list[dict], track_id: str, place: race.Venue | None = None, waypoints=()) -> str:
    """The track's name: its venue's own where it's a race track, else that of the hillclimb between its `waypoints`, else
    that of the road most of it runs on. A circuit on public roads is Albert Park, not Aughtie Drive. A stretch with no name
    goes by its number, as most of a British A road does between its towns, unless the track was given a name of its own."""
    if place is not None and place.name:
        return place.name
    if climb := catalogue.climb_between(waypoints):
        return climb.name
    names, given = Counter(), name_from_id(track_id)
    for r in runs:
        name, number = road_guide.named(r["tags"])
        if name or number:
            names[name or number, bool(name)] += r["to_m"] - r["from_m"]
    if not names:
        return given
    most, is_name = max(names, key=names.get)
    return most if is_name or given == UNNAMED else given


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    region = job_region(job.waypoints)
    scene = Scene.load(work.root / mesh_stage.STAGE)
    c = work.arrays(profile_stage.STAGE, "centreline.npz")
    sec = work.arrays(section_stage.STAGE, "section.npz")
    runs = work.read_json(route_stage.STAGE, "runs.json")
    place = race_track.venue(work)
    title = _title(runs, job.track_id, place, job.waypoints)
    lonlat = region.to_lonlat()
    east = -1.0 if region.mirrored else 1.0  # times an easting of the plan's
    state = police_car.state_name(region, list(zip(*lonlat.transform(c["xy"][::50, 0], c["xy"][::50, 1]))))

    out_root = work.stage(STAGE)
    track_dir = out_root / job.track_id
    if track_dir.exists():
        shutil.rmtree(track_dir)
    track_dir.mkdir(parents=True)

    scenes = [scene]
    if (work.root / scenery_stage.STAGE / "scene.json").exists():
        scenes.append(Scene.load(work.root / scenery_stage.STAGE))
        _match_far_ground(scenes, _grass_look(work))
    tree_ground = _tree_ground(work, scene)
    _stand_trunks(scenes, tree_ground)
    # The safety net: a tree's or a post's collider that stands on the road is dropped, with its tree, and logged, so a
    # build never fails validation on one (the scenery and mesh stages keep them off it; this catches a miss).
    dropped = _drop_colliders_on_road(scenes)
    crowding = _trees_crowding_signs(work, scenes)
    farm_ground = _FarmGround(work, c, scene)
    off_farm = farm_ground.drop_orchard_trees(scenes)
    attributions = _attributions(region, work)

    # Preview background: a hillshade of the DEM around the road, fading out with distance.
    dem = region.elevation(settings)
    _load_preview_ground(dem, c["xy"])
    xz_all = scene.frame.to_ac(c["xy"][:, 0], c["xy"][:, 1], c["z"])[:, [0, 2]]
    pframe = package.preview_frame(xz_all)
    shade, alpha = _preview_raster(dem, scene.frame, pframe, c["xy"])
    del dem

    ext = track_dir / "extension"
    ext.mkdir()
    snow_line = region.snow_line(c["xy"]) if region.snow_line is not None else None
    tree_list = _write_tree_fx(work, ext, without=[(d["x"], d["z"]) for d in dropped if d["what"] == "tree"]
                               + crowding + off_farm,
                               scene=scene, ground=tree_ground, settings=settings, lighter=job.lighter_trees,
                               snow_line=snow_line)
    del tree_ground
    memory.give_back()  # those two are over a gigabyte on a long road, and the rest of this stage needs as much

    width = sec["half_left"] + sec["half_right"]
    unsealed = _unsealed(sec)
    dirt = _dirt(sec)
    has_gravel = any(m.name.startswith("1GRAVEL") for m in scene.meshes)
    has_dirt = any(m.name.startswith("1DIRT") for m in scene.meshes)
    race_keys = {k for k in package.RACE_SURFACES for m in scene.meshes if m.name[:1].isdigit() and k in m.name}
    has_footway = any(m.name.startswith(kerbs_core.FOOTWAY) for m in scene.meshes)
    unsealed_m = _unsealed_m(c["s"], sec)
    stage_tags = package.stage_tags(unsealed_m, float(c["s"][-1] - c["s"][0]), job.circuit)
    unsealed_note = (f" {unsealed_m / 1000:.1f} km of {(c['s'][-1] - c['s'][0]) / 1000:.1f} km unsealed."
                     if unsealed_m > 0 else "")
    # On a track or a forestry, permit or farm road: say the real roads may be closed (the forestry research's Q8).
    access_note = route_stage.uses_restricted_roads(runs)
    if access_note:
        unsealed_note += " " + route_stage.ACCESS_LINE
    layouts = layouts_for(job.layouts.value)
    multi = len(layouts) > 1
    summary = {"title": title, **({"circuit": True} if job.circuit else {}), "unsealed_m": round(unsealed_m, 1), "layouts": {}}
    if crowding:
        summary["street_trees_off_signs"] = len(crowding)
    if dropped:  # off the road by the safety net (`_drop_colliders_on_road`)
        summary["colliders_dropped"] = dropped
    # Side roads' mouths, their stubs' flares included: no timing gate stands in one (`layout.gate_distances`).
    plan = mesh_stage.built_stubs(work, job)  # as built: less any the mesh stage left out
    mouths = junctions.mouths(route_stage.junctions(work, job), c["s"], c["xy"], c["heading"], sec["half_left"],
                              sec["half_right"], stubs=stubs.by_junction(plan))
    # Nor in a roundabout the route drives, between its ring's two ends (`core.roundabouts`).
    rings = mesh_stage.built_roundabouts(work, job)
    # On a bridge the kerb strip is drivable: a gate there reaches past it (`core.bridges`).
    decks = mesh_stage.built_bridges(work)
    # Nor along a slip ramp's taper, gore and nose island (`core.ramps`).
    ramps = mesh_stage.built_ramps(work, job)
    # Nor beside a pram ramp on the route's kerb, its wings included: its foot is drivable road reaching past where a
    # kerbed road's gate ends (`core.pram_ramps`).
    prams = mesh_stage.built_pram_ramps(work, job)
    # Nor in a tunnel: its walls stand where a gate's ends would.
    boxes = tunnels.boxes(mesh_stage.built_tunnels(work))
    kerbs = kerbs_core.Kerbs.from_section(sec)
    survey = section_stage.road_survey(work) if race_track.venue(work) is None else None
    shoulder = shoulders.widths(c["s"], survey) if survey is not None else None
    # Nor, for the stage boards alone, a driveway's, service road's or track's mouth (`junctions.find_driveways`).
    drive = junctions.mouths(route_stage.driveways(work, job), c["s"], c["xy"], c["heading"], sec["half_left"],
                             sec["half_right"])
    # The road as the mesh stage built it, every drivable surface past the kerb included: no gate's end stands on it
    # (`validate.gate_problems`, the rule validation checks), wherever the mouths above leave one.
    built_road = validate.RoadSurface([_physics_node(m) for m in scenes[0].meshes if validate.is_road_mesh(m.name)])
    logic = []
    line_at = race_track.start_m(place, c["xy"]) if place is not None else None
    race_ctx = drives = pits = None
    if place is not None:
        race_ctx = race_track.restore(race_track.context(place, c, sec, scene.frame, scene.meshes), work, mesh_stage.STAGE)
        drives = race_track.drives(place, race_ctx, job.layouts.value) if job.circuit else None
        pits = next((shapely.Polygon(r["outline"]) for r in race_ctx.records.get("pit_lane", []) if r["item"] == "lane"),
                    None)
    if drives is not None:  # a race track with several layouts: each its own road, with nothing of a street's on it
        layouts = [lay for lay, *_ in drives]
        multi = True
        for lay, road, _ in drives:
            wider = wide_start_gate(road, scene.frame, built_road, [], pits)

            def clear(d: float, road=road, wider=wider) -> bool:
                (_, left), (_, right) = gate_ends(road, scene.frame, d, wider)
                return not validate.gate_problems(built_road, left, right)

            logic.append((lay, road, [], wider, [], gate_distances(road, [], clear)))
    for lay in layouts if drives is None else []:
        road = RoadModel.from_arrays(c["s"], c["xy"], c["z"], c["heading"], c["curvature"], c["grade"],
                                     sec["half_left"], sec["half_right"], sec["slope_left"], sec["slope_right"],
                                     lay.reverse, **_kerb_arrays(sec))
        if place is not None and job.circuit:  # its real start line, whichever way it's driven, and its grid
            road.start_m = road.length - line_at if lay.reverse else line_at
            road.race_grid = RaceGrid.from_fact(place.facts.get("car_grid"))
        elif race_ctx is not None and race_ctx.finish_m is not None and not lay.reverse:
            road.run_between(line_at, race_ctx.finish_m)  # a hillclimb, bottom to top; down it, the usual places
        avoid = junctions.layout_intervals(mouths, c["s"], lay.reverse)
        if rings:
            avoid = sorted(avoid + rb_core.layout_intervals(rings, c["s"], lay.reverse))
        if ramps:
            avoid = sorted(avoid + ramps_core.layout_intervals(ramps, c["s"], lay.reverse))
        if prams:
            avoid = sorted(avoid + pram_core.layout_intervals(prams, c["s"], lay.reverse))
        if boxes:  # nor in a tunnel's box (`core.tunnels`)
            avoid = sorted(avoid + tunnels.layout_intervals(boxes, c["s"], lay.reverse))
        wider = [(a, b, bridges_core.KERB_M) for a, b in bridges_core.layout_intervals(decks, c["s"], lay.reverse)]
        wider += [(a, b, tunnels.KERB_M) for a, b in tunnels.layout_intervals(boxes, c["s"], lay.reverse)]
        if kerbs is not None:  # a gate on a kerbed town stretch stands GATE_BEHIND_M behind its kerb face
            wider += [(a, b, kerbs_core.CHANNEL_M + kerbs_core.GATE_BEHIND_M - GATE_OUTSIDE_EDGE_M)
                      for a, b in kerbs.intervals(c["s"], lay.reverse)]
        if shoulder is not None:  # and one on a sealed shoulder reaches past it (`core.shoulders`)
            wider += shoulders.intervals(c["s"], shoulder, lay.reverse)
        if place is not None and job.circuit:
            wider += wide_start_gate(road, scene.frame, built_road, wider, pits)
        board_avoid = (stage_boards.padded(junctions.layout_intervals(mouths, c["s"], lay.reverse), "side_road")
                       + stage_boards.padded(junctions.layout_intervals(drive, c["s"], lay.reverse), "driveway")
                       + stage_boards.padded(rb_core.layout_intervals(rings, c["s"], lay.reverse) if rings else [],
                                             "roundabout")
                       + stage_boards.padded(ramps_core.layout_intervals(ramps, c["s"], lay.reverse) if ramps else [],
                                             "slip_ramp")
                       + stage_boards.padded(pram_core.layout_intervals(prams, c["s"], lay.reverse) if prams else [],
                                             "pram_ramp")
                       + stage_boards.padded(tunnels.layout_intervals(boxes, c["s"], lay.reverse), "tunnel")
                       + stage_boards.padded(bridges_core.layout_intervals(decks, c["s"], lay.reverse), "bridge"))
        def fits(d: float, road=road, wider=wider) -> bool:
            (_, left), (_, right) = gate_ends(road, scene.frame, d, wider)
            return not validate.gate_problems(built_road, left, right)

        gates = gate_distances(road, avoid, fits)
        logic.append((lay, road, avoid, wider, sorted(board_avoid), gates))
    # The rally stage boards at each layout's own gates (`core.stage_boards`), or a circuit's painted start/finish line
    # (`core.start_line`): in that layout's KN5 alone.
    if job.circuit or place is not None:
        (out_root / STAGE_BOARDS).unlink(missing_ok=True)
        # A race track's start line, and a hillclimb's finish, are painted by its markings (`core.race`).
        plain = place is not None and any(name == "markings" for name, _ in race.items())
        boards = {lay.key: stage_boards.Built([] if plain else [start_line.mesh(road, scene.frame, placed[0])], [],
                                              {"boards": 0})
                  for lay, road, _, _, _, placed in logic}
        path = out_root / START_LINE_PNG
        start_line.texture().save(path)
        board_scene = Scene(scene.frame, materials=start_line.materials(), textures={start_line.TEXTURE: str(path)})
    else:
        boards = _stage_boards(logic, scene, work)
        board_scene = _board_scene(boards, scene.frame, out_root, region)
    # Spectators beside the stage (`core.spectators`), where every layout's cars leave them room.
    keep_off = [iv for ivs in (
        rb_core.layout_intervals(rings, c["s"], layouts[0].reverse) if rings else [],
        ramps_core.layout_intervals(ramps, c["s"], layouts[0].reverse) if ramps else [],
        pram_core.layout_intervals(prams, c["s"], layouts[0].reverse) if prams else [],
        tunnels.layout_intervals(boxes, c["s"], layouts[0].reverse),
        bridges_core.layout_intervals(decks, c["s"], layouts[0].reverse),
        kerbs.intervals(c["s"], layouts[0].reverse) if kerbs is not None else []) for iv in ivs]
    crowd_scene, crowd = _spectators(
        job, work, c, sec, logic, scenes, boards, junctions.layout_intervals(mouths, c["s"], layouts[0].reverse),
        junctions.layout_intervals(drive, c["s"], layouts[0].reverse), keep_off, out_root)
    if place is not None and job.spectators:
        crowd_scene, crowd = _race_crowd(work, place, race_ctx, scenes, out_root)
    if crowd_scene is not None:
        scenes.append(crowd_scene)
        summary["spectators"] = crowd
    # The street lights (`core.street_lights`), last: clear of all that stands beside the road, the boards included.
    # A circuit's pit boxes are placed after them, clear of them.
    light_mouths = shapely.unary_union(
        [junctions.mouth_area(m, c["s"], c["xy"], sec["half_left"], sec["half_right"]) for m in mouths]
        + [ramps_core.mouth_area(r, c["xy"], c["heading"], sec["half_left"], sec["half_right"]) for r in ramps])
    lamp_scene = _street_lights(work, c, sec, kerbs, scenes, boards, [road for _, road, *_ in logic], out_root,
                                rings, light_mouths, shoulders.posts(shoulder) if shoulder is not None else None)
    if lamp_scene is not None:
        scenes.append(lamp_scene)
    farm_scene = farm_ground.scene(sec, out_root, summary)
    if farm_scene is not None:
        scenes.append(farm_scene)
    parked = farm_ground.car_parks(out_root, summary)
    if parked is not None:
        scenes.append(parked)
    sports = farm_ground.sports_grounds(out_root, summary)
    if sports is not None:
        scenes.append(sports)
    plays = farm_ground.playgrounds(out_root, summary)
    if plays is not None:
        scenes.append(plays)
    # Damp road under wet forest (`core.damp`), last: all that reads the road by its meshes' names has. Such a track has
    # each layout twice, damp and dry, so the player picks the one that suits the day's weather.
    damp_doc = _damp(work)
    dry_road = scene.meshes
    if damp_doc is not None:
        scene.meshes, damp_mats = damp.split_road(scene.meshes, damp_doc, c["s"], c["xy"], scene.frame)
        for name, m in damp_mats.items():  # on dry country's loose roads, their own damp texture
            damp_mats[name] = dataclasses.replace(m, texture=_grass_look(work).road(m.texture))
        scene.materials |= damp_mats
        summary["damp_m"] = damp_doc["damp_m"]
    # What differs between the two: the road's meshes that were split, and what they were split into.
    dry_road, damp_road = _differing(dry_road, scene.meshes)
    damp_keys = {k for k in damp.KEYS for m in scene.meshes if m.name.startswith(f"1{k}_")}
    humps = _ai_humps(work, scene.frame)
    mat_scenes = scenes + ([board_scene] if board_scene is not None else [])
    # Round a roundabout's island the line keeps its room from it (`ai_line.ring_clearance`).
    ring_islands = {lay.key: rb_core.layout_islands(rings, c["s"], lay.reverse) if rings else [] for lay in layouts}
    _clear_grids([road for _, road, *_ in logic], scenes, built_road)
    lines = {lay.key: ai_line.build_lap(road, scene.frame, placed[0], islands=ring_islands[lay.key]) if job.circuit else
             ai_line.build(road, scene.frame, end_short_m=AI_END_SHORT_M, islands=ring_islands[lay.key])
             for lay, road, _, _, _, placed in logic}
    lines |= {lay.key: race_track.on_ground(lines[lay.key], own) for lay, _, own in drives or [] if own is not race_ctx}
    hosts, off_road = [], False  # what ONLINE.txt says of each layout
    race_built = {}
    if place is not None:  # what a race track's items give each layout (`core.race`)
        own_ctx = {lay.key: own for lay, _, own in drives or []}
        for lay, road, _, _, _, placed in logic:
            ctx = dataclasses.replace(own_ctx.get(lay.key, race_ctx), grid=grid(road), line=lines[lay.key])
            if not job.circuit:  # its lines are painted at its own gates, whichever way it's driven
                ctx.start_m, ctx.finish_m = (road.length - d if lay.reverse else d for d in placed)
            race_built[lay.key] = race_track.layout(ctx, lay)
        mat_scenes.append(_race_scene(race_built, region, scene.frame, out_root))
    # The replay cameras of any other road (`core.road_cameras`); a race circuit's are its own (`core.race.cameras`).
    (out_root / CAMERAS).unlink(missing_ok=True)
    replay = _replay_cameras(work, logic, lines, scenes) if place is None or not job.circuit else {}
    # Snow on the high ground in winter (`core.snow`), last: what reads the ground by its materials has.
    snowed = winter.lay(snow_line, scenes, MATERIAL_PROPS, grass_year.by_month(
        _grass_look(work), _grass_months(work), {name: m.texture for s in scenes for name, m in s.materials.items()}))
    snow_script = snowed.write(settings, ext) if snowed is not None else None
    tex, mats, mat_index = _materials_and_textures(settings, mat_scenes)
    _tunnel_materials(scene.meshes, mats, mat_index)
    # Every layout has the same meshes, but for its stage boards, a race track's own things, and the road where it's damp
    # or dry.
    blended = {name for s in mat_scenes for name, m in s.materials.items() if m.kind == "alpha_blend"}
    varying = {id(m) for m in damp_road}
    meshes = [_kn5_mesh(m, mat_index, m.material in blended) for s in scenes for m in s.meshes if id(m) not in varying]
    conditions = (damp.DAMP, damp.DRY_ROAD) if damp_doc is not None else ("",)
    road_meshes = {condition: [_kn5_mesh(m, mat_index, m.material in blended) for m in own]
                   for condition, own in zip(conditions, (damp_road, dry_road))}
    layout_meshes = {lay.key: [_kn5_mesh(m, mat_index, m.material in blended)
                               for m in boards[lay.key].meshes
                               + (race_built[lay.key].meshes if lay.key in race_built else [])] for lay in layouts}
    # Both ways along a damp road, or a dry one, it's the same road: a KN5 for each condition, where every layout has
    # something else for its own.
    road_names = ({condition: f"{job.track_id}_road_{condition}.kn5" for condition in conditions}
                  if len(conditions) > 1 and len(layouts) > 1 and all(layout_meshes.values()) else {})
    own_meshes = {(lay.key, condition): layout_meshes[lay.key] + ([] if road_names else road_meshes[condition])
                  for lay in layouts for condition in conditions}
    # A track with several layouts has what they share once, in a KN5 of its own.
    shared_name = f"{job.track_id}_{SHARED}.kn5" if len(own_meshes) > 1 else None
    if shared_name:
        meshes, own_meshes = _never_empty(meshes, own_meshes)
        # A material no mesh uses stays in the shared one, as ext_config.ini may name it.
        own_only = {m.material for own in (*own_meshes.values(), *road_meshes.values()) for m in own} - {
            m.material for m in meshes}
        kn5.write(track_dir / shared_name, root=job.track_id, dummies=[],
                  **_only(tex, mats, meshes, [i for i in range(len(mats)) if i not in own_only]))
    for condition, name in road_names.items():
        kn5.write(track_dir / name, root=job.track_id, dummies=[],
                  **_only(tex, mats, road_meshes[condition], sorted({m.material for m in road_meshes[condition]})))
    corners = validate.keeps_off_spawns([m for s in scenes for m in s.meshes]) if race_built else ()
    solid = cKDTree(corners) if len(corners) else None
    for (lay, road, avoid, wider, _, placed), condition in itertools.product(logic, conditions):
        key = damp.layout_key(lay.key, condition)
        dummies = logic_dummies(road, scene.frame, avoid, wider, placed)
        spots = [d for d in dummies if d.name.startswith("AC_START_")]
        islands, line = ring_islands[lay.key], lines[lay.key]
        if job.circuit:  # its pit boxes stand off the road: the game leaves stuck cars there (`core.pit_boxes`)
            there = [m for s in scenes for m in s.meshes] + boards[lay.key].meshes
            if lay.key in race_built:  # its start lights and marshals' huts
                there += race_built[lay.key].meshes
            boxes, shut_in = pit_boxes.place(road, scene.frame, there, line, placed[0], len(grid(road)))
            if len(boxes) < 2:
                log.warning("%s: no room beside the road for pit boxes; they stay on the grid", lay.key)
            dummies = pit_boxes.instead_of_grid(dummies, boxes, shut_in)
        if job.circuit:
            gates = dict(zip(("start", "sector_2", "sector_3"), placed))
            usual_places = (road.start_m, *((placed[0] + k * road.length / len(placed)) % road.length for k in (1, 2)))
        else:
            gates = dict(zip(("start", "finish"), placed))
            usual_places = (road.start_m, road.finish)
        extra = race_built.get(lay.key)
        if job.circuit and road.race_grid is not None:
            spots = race_track.standing(spots, line, solid)
        if extra is not None:
            dummies = race_track.with_dummies(dummies, extra.dummies, spots, extra.ai_lines.get("pit_lane.ai"))
        if job.circuit and road.race_grid is not None:
            dummies = race_track.matched(dummies, spots)
        moved = {k: round(d - usual, 1) for (k, d), usual in zip(gates.items(), usual_places)
                 if abs(d - usual) > 1e-6}
        pits = sum(1 for d in dummies if d.name.startswith("AC_PIT_"))
        stands = {d.name: d.position for d in dummies}  # on the road, the pit boxes are the grid's own spots
        off_road = not np.allclose(stands["AC_PIT_0"], stands["AC_START_0"])
        kdummies = [kn5.Kn5Dummy(d.name, kn5.dummy_matrix(d.position, d.forward, d.up)) for d in dummies]
        kn5_name = f"{job.track_id}_{key}.kn5" if key else f"{job.track_id}.kn5"
        own = own_meshes[lay.key, condition]
        content = (_only(tex, mats, own, sorted({m.material for m in own})) if shared_name
                   else {"textures": tex, "materials": mats, "meshes": meshes + own})
        kn5.write(track_dir / kn5_name, root=job.track_id, dummies=kdummies, **content)

        layout_dir = track_dir / key if key else track_dir
        ui_dir = track_dir / "ui" / key if key else track_dir / "ui"
        for d in (layout_dir / "data", layout_dir / "ai", ui_dir):
            d.mkdir(parents=True, exist_ok=True)
        if key:
            _write_text(track_dir / f"models_{key}.ini",
                        package.models_ini([kn5_name, *([road_names[condition]] if road_names else []), shared_name]),
                        encoding="ascii")

        ai_line.write(layout_dir / "ai" / "fast_lane.ai", line)
        lane_lines = race_track.ai_lines(extra.ai_lines, extra.dummies, dummies) if extra is not None else {}
        for name, other in lane_lines.items():
            ai_line.write(layout_dir / "ai" / name, other)
        tight = ""
        bend_d, bend_r = ai_line.road_radius(road, end_short_m=AI_END_SHORT_M)  # the road's bends, as validated
        if job.allow_tight_bends and bend_r.min() < validate.MIN_RADIUS_M:
            i = int(np.argmin(bend_r))
            tight = (f" Built as asked with a {bend_r[i]:.1f} m bend about {bend_d[i] / 1000:.1f} km in: "
                     "some cars can't turn that tightly, and AI cars may stop there.")

        xz = scene.frame.to_ac(road.e, road.n, road.z)[:, [0, 2]]
        map_png, map_ini = package.map_files(xz)
        map_png.save(layout_dir / "map.png")
        data = layout_dir / "data"
        _write_text(data / "map.ini", map_ini, encoding="ascii")
        _write_text(data / "surfaces.ini", package.surfaces_ini(gravel=has_gravel, footway=has_footway,
                                                                dirt=has_dirt, race=race_keys,
                                                                damp_keys=damp_keys if condition == damp.DAMP else (),
                                                                closed=race_track.closed_keys(lay, race_ctx)
                                                                if drives is not None else ()), encoding="ascii")
        _write_text(data / "lighting.ini", package.lighting_ini(), encoding="ascii")
        _write_text(data / "groove.ini", package.groove_ini(), encoding="ascii")
        _write_text(data / "crew.ini", package.crew_ini(), encoding="ascii")
        for name, text in (extra.data if extra is not None else {}).items():
            _write_text(data / name, text)
        if lay.key in replay:
            _write_text(data / road_cameras.FILE, replay[lay.key], encoding="ascii")
        # The AI at AI_GRAVEL_PACE over gravel and AI_DIRT_PACE over dirt up to the finish, slower into bends it would
        # take faster than the road allows (a crest, a steep descent, no banking: #63), then ramped down over the
        # run-off after the finish, to all but stopped where its line ends. The hints are fractions of the racing
        # line's own length, which is shorter than the road's. A sealed track with no such bend gets the run-off ramp
        # alone, as before.
        # The bends are found from the line as written, as the validator reads it back. Where the line apexes early
        # and the road is too narrow for the room the AI's slide out of the bend needs, the bend gets a hint too.
        # A circuit's are found round the start line too (`ai_line.lap_bend_hints`).
        find_bends = ai_line.lap_bend_hints if job.circuit else ai_line.bend_hints
        bends = find_bends(ai_line.read(layout_dir / "ai" / "fast_lane.ai"), ai_line.road_banking(road, line))
        bends += ai_line.exit_hints(line)
        if job.circuit:
            islands = ai_line.lap_islands(line, islands, road.length)
            if place is not None:  # where the venue's facts hold the AI back
                bends += ai_line.placed_hints(line, road, [(*x["xy"], x["pace"]) for x in place.facts.get("ai_paces", ())])
        bends += ai_line.ring_hints(line, islands)  # down a roundabout's arc, slower (`ai_line.ring_hints`)
        # The run-off ramp starts at the finish gate where it stands: moved out of a side road's mouth, it can be past
        # where the ramp would otherwise stop the AI (New Town reverse: gate 5.3 m on, every car stopped short of it).
        # With a STOP board standing in the run-off, the AI stops at it (`ai_line.runoff_hints`).
        loose = unsealed_runs(c["s"], unsealed, reverse=lay.reverse, dirt=dirt)
        if job.circuit:  # no finish to stop after
            hints = ai_line.lap_hints(line, road, unsealed=loose, bends=bends)
        else:
            stop_board = next((sp.d_m for sp in boards[lay.key].spots if sp.kind == "stop" and sp.sides), None)
            hints = ai_line.pace_hints(road.length, gates["finish"], line=line, bends=bends, stop_board=stop_board,
                                       unsealed=loose)
        if condition == damp.DAMP:  # slower over the damp stretches, on top of the rest
            wet = _damp_runs(damp_doc, c["s"], unsealed, dirt, reverse=lay.reverse)
            hints = damp.slower(hints, ai_line.lap_hints(line, road, unsealed=wet) if job.circuit else
                                ai_line.gravel_hints(wet, road.length, gates["finish"], line=line))
        if humps:
            hints = ai_line.lowest([*hints, *ai_line.hump_paces(line, humps, closed=job.circuit)])
        _write_text(data / "ai_hints.ini", package.ai_hints_ini(hints), encoding="ascii")

        if job.circuit:
            direction = package.turning(east * road.e, road.n)
            what = title if title.lower().endswith(("circuit", "track")) else f"{title} circuit"
            what, run_as = f"{what}, {direction}, a {road.length / 1000:.1f} km lap", direction
        else:
            direction = package.compass(float(np.arctan2(road.n[-1] - road.n[0], east * (road.e[-1] - road.e[0]))))
            what, run_as = f"{title}, {direction}bound", "point-to-point"
        told = ", ".join(x for x in (direction if multi else "", condition) if x)
        name = f"{title} ({told})" if told else title
        if drives is not None:  # by the layout's own name, "(reverse)" included
            name = f"{title}: {lay.label}"
        mid = len(road.e) // 2
        lon, lat = lonlat.transform(road.e[mid], road.n[mid])
        description = (
            f"{what}, generated from open data by mapcreator.{unsealed_note}{tight}{damp.ABOUT[condition]}"
            + (LIGHTER_TREES if job.lighter_trees else "") + " "
            + " ".join(a.line().rstrip(".") + "." for a in attributions)
            + " Requires Custom Shaders Patch (CSP)."
            + " Not affiliated with or endorsed by Kunos Simulazioni."
        )
        _write_text(ui_dir / "ui_track.json", package.ui_track_json(
            name=name, description=description,
            tags=["circuit" if job.circuit else "point to point", "real road",
                  *dict.fromkeys((region.country.lower(), state.lower()))] + stage_tags,
            lat=float(lat), lon=float(lon), country=region.country, city=state, length_m=road.length,
            width_m=(float(width.min()), float(width.max())), run=run_as, version=__version__,
            year=dt.date.today().year, priority=(1 if key and lay == layouts[0] and condition != damp.DRY_ROAD
                                            and (condition or not lay.reverse) else None), pitboxes=pits),
            encoding="ascii")
        package.outline_png(xz).save(ui_dir / "outline.png")
        package.preview_png(shade, alpha, pframe, xz).save(ui_dir / "preview.png")

        hosts.append(online.Host(name, key or "", pits))
        summary["layouts"][key or "main"] = {
            "name": name, "kn5": kn5_name, "length_m": round(road.length, 1), "ai_points": len(line.pos),
            "grid": pits,
            "top_speed_kmh": round(float(line.extra[:, 0].max() * 3.6), 1),
            "slowest_kmh": round(float(line.extra[:, 0].min() * 3.6), 1),
            "ai_tightest_radius_m": round(float(line.extra[:, 4].min()), 1),
            "road_tightest_radius_m": round(float(bend_r.min()), 1),
            # Each risky bend's hint: metres along the AI line where its full pace holds, and the pace.
            "bend_hints": [[round(b.start), round(b.end), b.pace] for b in bends],
            # Each early apex the line keeps room from the outside edge for: metres along the AI line, and whether
            # the road was too narrow for it (then it's hinted above).
            "exit_clearance": [[round(a), round(b), short] for a, b, _, short in line.exits or []],
            "stage_boards": boards[lay.key].stats["boards"],
        } | ({"gates_m": {k: round(d, 1) for k, d in gates.items()},
              "pits_off_road": len(boxes) if len(boxes) >= 2 else 0} if job.circuit else {}) | ({"gates_moved_m": moved} if moved else {})

    _write_text(track_dir / online.FILE, online.notes(title, job.track_id, hosts, off_road=off_road, right=region.mirrored), encoding="utf-8")
    power_geo = work.root / scenery_stage.STAGE / "power.geojson"
    if power_geo.exists():
        shutil.copyfile(power_geo, track_dir / "power.geojson")
    start, finish = ({-1 if lay.reverse else 1: road.length - placed[k] if lay.reverse else placed[k]
                      for lay, road, *_, placed in logic} for k in ((0, 0) if job.circuit else (0, 1)))
    guided = _write_road_guide(work, track_dir, c, scene.frame, closed=job.circuit, start=start, finish=finish)
    mixes = combined.gather([work.root / m.STAGE for m in (route_stage, section_stage, mesh_stage, scenery_stage)],
                            track_dir / combined.FILE)
    snowy_trees = tree_list[3] if tree_list else []
    if snowed is not None or snowy_trees:
        attributions += [a for a in snow_line.credits if a not in attributions]
        summary["snow_from_m"] = min(h for h in snow_line.heights if h is not None)
    osm_note = osm_roads.selection_note(route_stage.osm_selection(work, settings), build=buildinfo.version(),
                                        source_url=settings.source_url)
    _write_attribution(track_dir, attributions, title, power_geojson=power_geo.exists(), guided=guided, mixes=mixes,
                       osm_note=osm_note, side_roads=bool(plan) or bool(ramps), rings=bool(rings), access_note=access_note,
                       surveyed_widths="unsurveyed_width" in sec,
                       notes=_railway_notes(work)
                       + [note for note, name in ((lane_marks.ATTRIBUTION_NOTE, mesh_stage.LANES),
                                                  (signal_lines.ATTRIBUTION_NOTE, mesh_stage.SIGNAL_LINES),
                                                  (hold_lines.ATTRIBUTION_NOTE, mesh_stage.HOLD_LINES),
                                                  (centre_lines.ATTRIBUTION_NOTE, centre_lines.FILE),
                                                  (road_wear.ATTRIBUTION_NOTE, mesh_stage.ROAD_WEAR))
                          if (work.root / mesh_stage.STAGE / name).exists()]
                       + [m.ATTRIBUTION_NOTE for m in (bus_stops, speed_humps) if m.MATERIAL in mat_index]
                       + [m.ATTRIBUTION_NOTE for m in (tram_wires, rail_wires) if m.WIRE_MATERIAL in mat_index]
                       + _sign_notes(work)
                       + _survey_notes(work)
                       + [ARCHES_LINE] * any(b.get("arches") for b in mesh_stage.built_bridges(work))
                       + [TIMBER_LINE] * any(b.get("timber") for b in mesh_stage.built_bridges(work))
                       + [SEASONS_LINE] * bool(tree_list and set(tree_list[2]) & set(treefx.DECIDUOUS))
                       + [snow.NOTE] * bool(snowed is not None or snowy_trees)
                       + [SPECTATORS_LINE] * (crowd_scene is not None)
                       + [landmarks.ATTRIBUTION_NOTE] * (work.root / scenery_stage.STAGE
                                                         / scenery_stage.LANDMARKS).exists()
                       + [rubber.ATTRIBUTION_NOTE] * (rubber.ITEM in mat_index)
                       + [roof_panels.ATTRIBUTION_NOTE] * (roof_panels.MATERIAL in mat_index),
                       fences=_fenced(work), street_lights=_lights_note(work) if lamp_scene is not None else "",
                       race_estimates=any(r.get("estimated") for r in race_track.records(work, mesh_stage.STAGE)),
                       fern_note=_fern_note(work),
                       shrub_note=_shrub_note(work), farm_note=_farm_note(work), parked_note=_parked_note(work),
                       damp_note=damp.NOTE if damp_doc is not None else ())
    water_file = work.root / mesh_stage.STAGE / "water.json"
    water_type = json.loads(water_file.read_text(encoding="utf-8")).get("type") if water_file.exists() else None
    summary["tree_fx_trees"] = tree_list[1] if tree_list else 0
    # The terrain's materials: `terrain`, or with ground classes those of the classes present (`core.grass`).
    ground = snow.with_copies([c.material for c in grass.CLASSES if c.material in mat_index], mat_index)
    verge = snow.with_copies(["grass"], mat_index) if "grass" in mat_index else []
    pack = any(m in mat_index for m in grass.PACK_MATERIALS)
    look = _grass_look(work)
    if pack:
        summary["grass_fx_atlas_mb"] = _write_grass_atlas(settings, ext, look)
    # Cycling lights (the job's `signals: cycling`): the track script that lights the lens meshes in turn, next to
    # ext_config.ini, which loads it (`core.signals.cycle_script`). A flashing build has no lens meshes and no script.
    cycle = signals.cycle_script([m.name for s in scenes for m in s.meshes])
    if cycle is not None:
        _write_text(ext / signals.SCRIPT_FILE, cycle, encoding="ascii")
        summary["signals"] = "cycling"
    # The flags at a race track's marshal posts, waved by a script of their own (`core.marshal_flags`).
    flags = marshal_flags.script([m for s in scenes for m in s.meshes])
    if flags is not None:
        _write_text(ext / marshal_flags.SCRIPT_FILE, flags, encoding="ascii")
    # Its wind turbines' and farm windmills' turning (`core.landmarks`).
    turning = landmarks.script([m for s in scenes for m in s.meshes])
    if turning is not None:
        _write_text(ext / landmarks.SCRIPT_FILE, turning, encoding="ascii")

    # The ground's textures for the months its grass isn't as built, and the script that gives it them (`core.grass_year`).
    year = _write_grass_year(settings, work, ext, look, mats)
    if year:
        summary["grass_year"] = year

    def present(*names: str) -> list[str]:  # of these materials, the track's, each with its copy inside a tunnel
        return [n for name in names for n in (name, name + rain.TUNNEL_SUFFIX) if n in mat_index]

    _write_text(ext / "ext_config.ini", package.ext_config_ini(
        grass_materials=[n for n in [*verge, *ground] if grass.grows(snow.base(n), look)],
        road_materials=present("road", "road_plain", *cobbles.MATERIALS.values(), RACE_ROAD, "kerb", speed_humps.MATERIAL)
        + damp.materials(("road", "road_plain"), mat_index), version=__version__,
        # A taped side track's mouth (`stub_closures.mouth_mesh`) hides the grass under it as the loose road does.
        gravel_materials=present("gravel", "gravel_narrow", "dirt", "dirt_narrow", stub_closures.MOUTH_MATERIAL)
        + damp.materials(("gravel", "gravel_narrow", "dirt", "dirt_narrow"), mat_index),
        grassy_gravel=present("gravel_narrow", "dirt_narrow")
        + damp.materials(("gravel_narrow", "dirt_narrow"), mat_index),
        bare_ground=[n for n in ground if not grass.grows(snow.base(n), look)],
        grass_fx=snow.grass_fx(grass.grass_fx(mat_index, look), mat_index) if pack else None,
        dirt_colours=(_tyre_dirt(settings, look.road("gravel_road" if has_gravel else "dirt_road"), look.verge)
                      if has_gravel or has_dirt else None),
        # The lakes' and the fords' water (`core.gates`), and the far ground's, take CSP's water shader; the ground shows
        # through a ford's.
        water_materials=[n for n in ("water", far_ground.WATER) if n in mat_index],
        shallow_water=[n for n in (gates_core.WATER_MATERIAL,) if n in mat_index],
        water_type=water_type or "LAKE",
        # No grass through water: near its banks a river's bed is shallower than the grass is tall. Nor through a
        # crossing road's fading end, which lies on the terrain, nor through a race track's ripple strips, which lie on
        # the verge, and its own tarmac and traps.
        grass_free=[n for n in mat_index if n in ("water", gates_core.WATER_MATERIAL, bus_stops.MATERIAL,
                                                         *railways.GRASS_FREE)
                    or n.endswith(crossing_roads.FADE_SUFFIX) or n in race_track.ground_materials(scene.meshes)],
        tree_list=tree_list[0] if tree_list else None,
        tree_seasons=treefx.seasons(tree_list[2], snowy_trees, snow.tree_lut(snow.tree_line(snow_line)[1]) if snowy_trees
                                    else (), north=getattr(region, "north", False)) if tree_list else ((), {}),
        tree_surfaces=[*ground, *verge],
        retro_materials=retro_materials(mat_scenes, mats),
        night_glow={name: furniture.SIGN_FACE_GLOW for name in SIGN_FACES},
        # The traffic signals' amber, flashing (`core.signals`, Q1 of the traffic lights research).
        flashing=([signals.AMBER_MATERIAL], signals.flash_condition(), signals.FLASH_EMISSIVE)
        if signals.AMBER_MATERIAL in mat_index else None,
        scripts=[f for f, text in ((signals.SCRIPT_FILE, cycle), (marshal_flags.SCRIPT_FILE, flags),
                                 (landmarks.SCRIPT_FILE, turning), (grass_year.SCRIPT_FILE, year or None),
                                 (snow.SCRIPT_FILE, snow_script))
                 if text is not None],
        # The route's tunnels' lights (`core.tunnels`).
        tunnel_lights=tunnels.LIGHT_MATERIAL in mat_index,
        tunnel_inside=tunnels.inside_meshes(m.name for m in scene.meshes),
        street_lights=street_lights.kinds_lit(mat_index),
        canopy_lights=canopies.LIGHT in mat_index,
        other_materials=list(mat_index)),  # how the rest take rain (`core.rain`)
        encoding="ascii")
    _write_centreline(track_dir, job, c, sec, region, lonlat, attributions, plan, rings, ramps)

    if built_as_a_mirror(region, work):
        turn_over.track(track_dir)

    zip_path = out_root / f"{job.track_id}.zip"
    # Level 3: the same size as the default 6 on a KN5 (83%), in a quarter of the time (1.9 s against 7.2 s
    # for a 90 MB KN5).
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(track_dir.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out_root).as_posix())
    summary["zip_mb"] = round(zip_path.stat().st_size / 1e6, 1)
    summary["kn5_mb"] = round(sum(p.stat().st_size for p in track_dir.glob("*.kn5")) / 1e6, 1)
    return summary


def built_as_a_mirror(region, work: WorkDir) -> bool:
    """Whether a road's finished track is turned over (`core.turn_over`). One road of several is left as it's built, and
    the joined track is turned over as a whole (`pipeline.network_track`)."""
    return region.mirrored and joins.load(work) is None


def _differing(a: list, b: list) -> tuple[list, list]:
    """The meshes of `a` that aren't in `b`, and of `b` that aren't in `a`: the very same objects, not equal ones."""
    in_a, in_b = {id(m) for m in a}, {id(m) for m in b}
    return [m for m in a if id(m) not in in_b], [m for m in b if id(m) not in in_a]


def _never_empty(shared: list, own: dict[tuple, list]) -> tuple[list, dict[tuple, list]]:
    """The layouts' shared meshes and their own, with one of the shared ones moved to every layout where any layout has
    none of its own: a KN5 with no mesh in it has never been tried in the game."""
    if all(own.values()):
        return shared, own
    return shared[:-1], {k: [*meshes, shared[-1]] for k, meshes in own.items()}


def _only(tex: dict[str, bytes], mats: list[kn5.Kn5Material], meshes: list[kn5.Kn5Mesh], used: Sequence[int]) -> dict:
    """What `kn5.write` needs for a KN5 of `meshes` with only the materials numbered `used`, and their textures."""
    number = {old: new for new, old in enumerate(used)}
    kept = [mats[i] for i in used]
    names = {t for m in kept for t in m.textures.values()}
    return {"textures": {n: data for n, data in tex.items() if n in names}, "materials": kept,
            "meshes": [dataclasses.replace(m, material=number[m.material]) for m in meshes]}


def _kn5_mesh(m, mat_index: dict[str, int], blended: bool = False) -> kn5.Kn5Mesh:
    return kn5.Kn5Mesh(m.name, mat_index[m.material], m.positions, m.normals, m.uvs, m.triangles,
                       cast_shadows=m.renderable and m.cast_shadows and not blended, renderable=m.renderable,
                       transparent=blended, lod_out_m=m.lod_out_m, visible=m.visible, pivot=m.pivot)


# Ground that isn't open country: what the far ground's never takes after.
NOT_OPEN_GROUND = {grass.BY_KEY[k].material for k in (grass.FOREST, grass.CANOPY, grass.WOODLAND, grass.BARE, grass.CUT,
                                                      grass.PAVED, grass.STREET, grass.GRAVEL, grass.OVAL, grass.COURT,
                                                      grass.SAND, grass.BUSH)}


# Wooded country far off, in the looks where trees stand apart on ground that shows between them: that ground's texture,
# not the closed canopy a forest is (`far_ground.TEXTURES`).
FAR_WOODS = {grass.ARID.key: "ground_scrub_red", grass.SAVANNA_LOOK.key: "ground_savanna"}


def _match_far_ground(scenes: list[Scene], look: grass.Look = grass.TASMANIA) -> None:
    """Gives the far ground (`core.far_ground`) the textures of the track's own, so the country looks alike past its
    edge: its open country what most of the track's open ground has, its woods what suits the track's look, and its water
    the track's own. The scenery stage, which builds it, runs beside the mesh stage, which knows."""
    own, far = scenes

    def take(name: str, texture: str) -> None:
        if texture in own.textures:
            far.textures[texture] = own.textures[texture]
        far.materials[name] = dataclasses.replace(far.materials[name], texture=texture)

    if far_ground.TREES in far.materials and look.key in FAR_WOODS:
        take(far_ground.TREES, FAR_WOODS[look.key])
    if far_ground.WATER in far.materials and "water" in own.materials:
        near = own.materials["water"]
        far.materials[far_ground.WATER] = dataclasses.replace(near, name=far_ground.WATER,
                                                              properties=near.properties or MATERIAL_PROPS["water"])
        take(far_ground.WATER, near.texture)
    if far_ground.OPEN not in far.materials:
        return
    area = Counter()
    for m in own.meshes:
        if m.name.startswith("1GRASS_T"):
            p = np.asarray(m.positions, float)[np.asarray(m.triangles)]
            area[m.material] += float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())
    open_ground = [(name, a) for name, a in area.most_common() if name not in NOT_OPEN_GROUND]
    if open_ground:
        take(far_ground.OPEN, own.materials[open_ground[0][0]].texture)


def wide_start_gate(road: RoadModel, frame, built_road: validate.RoadSurface, wider: list, lane=None) -> list:
    """`layout.gate_ends`' `wider` for a race track whose start/finish gate would end on the pit lane's way out (Phillip
    Island), or short of the pit lane (`lane`, its outline) where that runs past the line (Symmons Plains): what more
    both ends need, so the gate stands at the painted line and times a car in the pit lane too. Nothing where it stands
    clear as it is, or no gate up to START_GATE_WIDER_M wider does. A gate never reaches the track's next pass."""
    at = road.start_m
    here = max([m for a, b, m in wider if a <= at <= b], default=0.0)
    line = shapely.LineString(np.column_stack([road.e, road.n]))

    def ends(more: float) -> list[np.ndarray]:
        return [p for _, p in gate_ends(road, frame, at, [(at - 0.5, at + 0.5, float(here + more))])]

    def across(more: float) -> np.ndarray:
        return np.array([frame.from_ac(p)[:2] for p in ends(more)], dtype=float).reshape(2, 2)

    def short_of_lane(more: float) -> bool:
        """Whether some of the pit lane lies further out than the gate, near enough for a gate to reach."""
        return any(shapely.LineString(p).intersects(lane) for p in zip(across(more), across(START_GATE_WIDER_M)))

    def crosses_once(more: float) -> bool:
        return shapely.get_num_geometries(line.intersection(shapely.LineString(across(more)))) <= 1

    fits = [m for m in np.arange(0.0, START_GATE_WIDER_M + 0.1, 0.5)
            if (m == 0 or crosses_once(m)) and not validate.gate_problems(built_road, *ends(m))]
    past = [m for m in fits if not short_of_lane(m)] if lane is not None else []
    more = float((past or fits or [0.0])[0])
    return [(at - 0.5, at + 0.5, here + more)] if more else []


GRID_SLACK_M = 0.1  # a longer grid's spots are held to the validator's own rules, and this much more


def _clear_grids(roads: list[RoadModel], scenes: list[Scene], built_road: validate.RoadSurface) -> None:
    """Leaves out the longer grids' spots the validator would refuse (`layout.leave_out_taken`), as it measures them: with
    a post, pole or trunk too near, a kerb, or no road under them at the height planned. Trees and street lights were kept
    off them, but a sign, a gate post or a power pole stands where it really is."""
    from scipy.spatial import cKDTree

    meshes, frame = [m for s in scenes for m in s.meshes], scenes[0].frame
    solid = validate.keeps_off_spawns(meshes)
    posts = cKDTree(solid) if len(solid) else None
    kerb = [np.asarray(m.positions, float)[np.asarray(m.triangles)][:, :, [0, 2]] for m in meshes
            if kerbs_core.is_ramp(m.name) or kerbs_core.is_pram(m.name)]
    ramps = shapely.STRtree(shapely.polygons(np.concatenate(kerb))) if kerb else None
    low, high = validate.SPAWN_HEIGHT

    def clear(at: np.ndarray) -> bool:
        x, y, z = at
        h = built_road.height(x, z, below=y + 1.0)
        return (h is not None and low <= y - h <= high
                and (posts is None or posts.query([x, z])[0] >= validate.TRUNK_SPAWN_CLEARANCE_M + GRID_SLACK_M)
                and (ramps is None or not len(ramps.query(shapely.Point(x, z), predicate="dwithin",
                                                          distance=validate.SPAWN_KERB_MIN_M + GRID_SLACK_M))))

    for road in roads:
        n = leave_out_taken(road, frame, clear)
        if n:
            log.info("grid: %d places left out, with something too near them; %d left", n, len(grid(road)))


def _stage_boards(logic: list, scene: Scene, work: WorkDir) -> dict[str, stage_boards.Built]:
    """Each layout's stage boards (`core.stage_boards`), by layout key, from its own gates as `logic_dummies` places
    them: planned clear of its mouths and the like (`board_avoid`), standing on the mesh stage's ground, and none left
    standing on its road as built (the safety net). Their records go to `STAGE_BOARDS`."""
    plans = {}
    areas = []
    for lay, road, _avoid, _wider, board_avoid, (start, finish) in logic:
        spots = stage_boards.plan(road.length, start, finish, board_avoid, queue_m(road))
        plans[lay.key] = (spots, start, finish)
        for sp in spots:
            if sp.d_m is not None:
                p = road.at(sp.d_m)
                r = max(p["half_left"], p["half_right"]) + 12.0
                areas.append((p["e"] - r, p["n"] - r, p["e"] + r, p["n"] + r))
    top = stub_closures.TopSurface(scene.meshes, scene.frame, areas,
                                   prefixes=stub_closures.GROUND_PREFIXES + (kerbs_core.FOOTWAY,))
    road_meshes = [m for m in scene.meshes if validate.is_road_mesh(m.name)]
    on_road = validate.RoadSurface(validate.mesh_nodes(road_meshes)["nodes"]).covers if road_meshes else None
    out, doc = {}, {"version": stage_boards.FORMAT_VERSION, "layouts": {}}
    for lay, road, _avoid, wider, _, _ in logic:
        spots, start, finish = plans[lay.key]
        built = stage_boards.build(spots, road, scene.frame, wider=wider, ground=top, on_road=on_road)
        out[lay.key] = built
        dropped = [f"{sp.kind} {side}" for sp in spots for side, why in sp.dropped.items()]
        if dropped:
            log.warning("stage boards dropped, standing on the road (%s): %s", lay.key or "main", ", ".join(dropped))
        doc["layouts"][lay.key or "main"] = {"reverse": lay.reverse, "length_m": round(road.length, 1),
                                             "gates_m": {"start": round(start, 1), "finish": round(finish, 1)},
                                             "boards": built.records(), "count": built.stats["boards"]}
    work.write_json(STAGE, STAGE_BOARDS, doc)
    return out


def _board_scene(boards: dict[str, stage_boards.Built], frame, out_root, region) -> Scene | None:
    """The stage boards' materials and atlas as a scene with no meshes of its own (each layout's go in its KN5 alone),
    for the KN5s' materials and textures and ext_config.ini's night values; None with no boards at all."""
    if not any(b.meshes for b in boards.values()):
        return None
    path = out_root / STAGE_BOARDS_PNG
    keep_right.drawn(region, stage_boards.TEXTURE, stage_boards.atlas(), stage_boards.shares()).save(path)
    return Scene(frame, materials=stage_boards.materials(), textures={stage_boards.TEXTURE: str(path)})


def _trees_near(work: WorkDir, frame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The track's trees as `spectators.Surroundings` has them: `trunks`, `tree_height`, `bushes` and `branches`."""
    trunks, heights, bushes = np.zeros((0, 2)), np.zeros(0), np.zeros((0, 4))
    branches = np.zeros((0, 3))
    placement = work.root / scenery_stage.STAGE / "treefx" / "placement.npz"
    if placement.exists():
        with np.load(placement) as t:
            e, n, _ = frame.from_ac(np.asarray(t["pos"], float).reshape(-1, 3))
            trunks = np.column_stack([e, n])
            names = [str(k) for k in t["names"]]
            model_h = np.array([treefx.model_height(k) if k in treefx.MODEL_NAMES else 5.0 for k in names])
            heights = model_h[t["model"]] * t["size"] if len(e) else heights
            box = {k: treefx.shrub_model(name).box for k, name in enumerate(names) if name in treefx.SHRUBS}
            low = np.isin(t["model"], list(box))
            if low.any():  # the bushes: kept off by their spread, and seen over where they're low
                tall, wide = np.array([box[int(k)] for k in t["model"][low]]).T * t["size"][low]
                bushes = np.column_stack([trunks[low], wide * t["width"][low], tall])
                trunks, heights = trunks[~low], heights[~low]
            reach = np.zeros(int((~low).sum()))
            for k in np.unique(t["model"][~low]):  # a young pine's branches start under head height
                mine = t["model"][~low] == k
                reach[mine] = treefx.reach_below(treefx.model(names[int(k)]), t["size"][~low][mine], spectators.HEAD_M)
            reach *= t["width"][~low]
            branches = np.column_stack([trunks, reach])[reach > spectators.TRUNK_CLEAR_M - spectators.BUSH_CLEAR_M]
    return trunks, heights, bushes, branches


def _race_crowd(work: WorkDir, place: race.Venue, ctx: race.Context, scenes: list[Scene],
                out_root) -> tuple[Scene | None, dict | None]:
    """A race track's crowd (`core.race.crowd`) as a scene, and its numbers; (None, None) where nobody has a place."""
    frame = scenes[0].frame
    doc = work.read_json(mesh_stage.STAGE, race_track.RECORDS)
    patches = [race.Patch(p["id"], shapely.geometry.shape(p["area"]), ctx.ground, p["key"], p["material"])
               for p in doc["patches"]]
    ctx = dataclasses.replace(ctx, patches=patches, tarmac=shapely.union_all(
        [ctx.tarmac, *(p.outline for p in patches if p.key in package.SEALED_KEYS)]))
    flat = (*race_track.GROUND_PREFIXES, "1KERB", "RACEPAINT", "POWER_WIRES")
    standing = [m for s in scenes for m in s.meshes if m.renderable and not m.name.startswith(flat)]
    trunks, _, bushes, branches = _trees_near(work, frame)
    road = types.SimpleNamespace(e=ctx.xy[:, 0], n=ctx.xy[:, 1])
    groups = race_crowd.place(place, ctx, race_crowd.Surroundings(
        spectators.footprints(standing, frame, road, race_track.GROUND_REACH_M), trunks, bushes, branches))
    kinds = Counter(g.kind for g in groups)
    stats = {"groups": len(groups), "people": sum(len(g.people) for g in groups), "by_kind": dict(kinds)}
    work.write_json(STAGE, SPECTATORS, {"version": spectators.FORMAT_VERSION, **stats,
                                        "drawn": [g.record() for g in groups]})
    log.info("race track crowd: %d people in %d groups", stats["people"], len(groups))
    if not groups:
        return None, None
    return _crowd_scene(groups, frame, out_root), stats


def _crowd_scene(groups: list, frame, out_root) -> Scene:
    png = out_root / f"{spectators.TEXTURE}.png"
    spectators.atlas().save(png)
    return Scene(frame, spectators.build(groups, frame), spectators.materials(),
                 textures={spectators.TEXTURE: str(png)})


def _spectators(job: Job, work: WorkDir, c, sec, logic: list, scenes: list[Scene], boards: dict, mouths: list,
                ways: list, keep_off: list, out_root) -> tuple[Scene | None, dict | None]:
    """The spectators (`core.spectators`) as a scene, and their numbers; (None, None) unless the job asks for
    them (`Job.spectators`), on a circuit (a race track has `_race_crowd`), or where no group has a safe place. The
    same groups in every layout, clear of all of them, of what stands in `scenes` and `boards`, and of the trees.
    `mouths`, `ways` (driveways and tracks) and `keep_off`: stretches along the first layout. Their records go to
    `SPECTATORS`."""
    (out_root / SPECTATORS).unlink(missing_ok=True)
    if not job.spectators or job.circuit or race_track.venue(work) is not None:
        return None, None
    frame, first = scenes[0].frame, logic[0][1]
    meshes = [m for s in scenes for m in s.meshes if m.renderable] + [m for b in boards.values() for m in b.meshes]
    drivable = [m for m in scenes[0].meshes if validate.is_road_mesh(m.name)]
    water = [m for m in meshes if m.name.startswith(("WATER", gates_core.FORD_PREFIX))]
    skip = {id(m) for m in drivable + water}
    standing = [m for m in meshes if id(m) not in skip and not m.name.startswith(("1GRASS", "POWER_WIRES"))]
    trunks, heights, bushes, branches = _trees_near(work, frame)
    records = route_stage.driveways(work, job)
    lanes = [shapely.LineString(r["line"]).buffer(float(r.get("width_m") or 3.5) / 2 + 2.0)
             for r in records if len(r.get("line") or []) > 1]
    targets = []
    for lay, road, *_ in logic:
        for spot in boards[lay.key].spots:
            if spot.d_m is not None:
                targets += [(road, spot.d_m, spectators._beside(road, spot.d_m, side, stage_boards.BEYOND_EDGE_M)[0])
                            for side in spot.sides]
    tapes = stub_closures.sight_lines(records, c, sec)
    near = spectators.Surroundings(
        mouths=mouths, keep_off=[*keep_off, *ways], access=[(a + b) / 2 for a, b in [*mouths, *ways]],
        standing=spectators.footprints(standing, frame, first) + lanes,
        drivable=spectators.footprints(drivable, frame, first), water=spectators.footprints(water, frame, first),
        sight=spectators.sight_lines([r for _, r, *_ in logic], targets)
        + (list(tapes.geoms) if tapes is not None else []),
        trunks=trunks, tree_height=heights, bushes=bushes, branches=branches)
    groups, wanted = spectators.place(
        [(road, *placed) for _, road, *_, placed in logic], near,
        lambda areas: stub_closures.TopSurface(scenes[0].meshes, frame, areas))
    people = sum(len(g.people) for g in groups)
    kinds = Counter(g.kind for g in groups)
    stats = {"groups": len(groups), "people": people, "by_kind": {k: kinds[k] for k in spectators.KINDS if kinds[k]}}
    work.write_json(STAGE, SPECTATORS, {"version": spectators.FORMAT_VERSION, **stats, "wanted": wanted,
                                        "layout": logic[0][0].key or "main", "drawn": [g.record() for g in groups]})
    log.info("spectators: %d in %d groups (%s)", people, len(groups), dict(kinds))
    if not groups:
        return None, None
    return _crowd_scene(groups, frame, out_root), stats


def _race_scene(built: dict, region, frame, out_root) -> Scene:
    """The materials and textures of what a race track's items give its layouts, as a scene with no meshes of its own:
    each layout's go in its KN5 alone."""
    materials, paths = {}, {}
    for b in built.values():
        materials |= b.materials
        for name, image in b.textures.items():
            paths[name] = str(out_root / f"{name}.png")
            keep_right.words(region, image, b.words.get(name, ())).save(paths[name])
    return Scene(frame, materials=materials, textures=paths)


VIEW_BLOCK_M = 400.0  # views reach across many of `_TopNear`'s usual blocks: bigger ones take a quarter of the time


def _replay_cameras(work: WorkDir, logic: list, lines: dict, scenes: list[Scene]) -> dict[str, str]:
    """Each layout's `data/cameras.ini` (`core.road_cameras`), by its key. What was planned goes to `CAMERAS`."""
    frame, meshes = scenes[0].frame, [m for s in scenes for m in s.meshes]
    trees = np.zeros((0, 5))
    placement = work.root / scenery_stage.STAGE / "treefx" / "placement.npz"
    if placement.exists():
        with np.load(placement) as t:
            crowns = np.array([road_cameras.crown(treefx.model(str(k))) for k in t["names"]]).reshape(-1, 3)
            foot = np.column_stack(frame.from_ac(np.asarray(t["pos"], float).reshape(-1, 3)))
            trees = road_cameras.plants(foot, crowns[t["model"]], t["size"], t["width"])
    near = road_cameras.Surroundings(
        ground=mesh_stage._TopNear(meshes, frame, (*stub_closures.GROUND_PREFIXES, kerbs_core.FOOTWAY), VIEW_BLOCK_M),
        roofs=mesh_stage._TopNear(meshes, frame, ("BUILDING", "LANDMARK"), VIEW_BLOCK_M),
        plants=trees)
    files, record = {}, {}
    for lay, road, *_, placed in logic:
        views = road_cameras.plan(road, lines[lay.key], placed, near, frame)
        text = road_cameras.write(views, lines[lay.key], road.closed, frame)
        if text is not None:
            files[lay.key] = text
        record[lay.key or "main"] = [
            {"at": [round(float(x), 2) for x in v["at"]], "from_m": round(v["from"], 1), "to_m": round(v["to"], 1),
             "seen": round(v["seen"], 2), "fov": v["fov"]} for v in views]
    work.write_json(STAGE, CAMERAS, {"version": road_cameras.FORMAT_VERSION, "layouts": record})
    log.info("replay cameras: %s", {k: len(v) for k, v in record.items()})
    return files


def _street_lights(work: WorkDir, c, sec, kerbs, scenes: list[Scene], boards: dict, roads: list[RoadModel],
                   out_root, rings: list[dict] = (), mouths=None, clear=None) -> Scene | None:
    """The street lights (`core.street_lights`) as a scene, from the mesh stage's plan of where a column may stand; None
    without one. `rings`: the roundabouts as built, lit round their outer edge. Kept clear of what stands beside the
    road in `scenes` and `boards`, of the trees' trunks, of every layout's spawns, off the road as built (every side
    road, kerb ramp and pram ramp of it) and the streets drawn on the ground beside it, out of the `mouths` of side
    roads and slip ramps, behind the sealed shoulders (`clear`: `shoulders.posts`), and out from under the bridges over
    the route. Their records go to `STREET_LIGHTS`."""
    (out_root / STREET_LIGHTS).unlink(missing_ok=True)
    path = work.root / mesh_stage.STAGE / mesh_stage.STREET_LIGHTS
    if not path.exists():
        return None
    with np.load(path) as a:
        plan = street_lights.Plan.from_arrays(dict(a))
    frame = scenes[0].frame
    meshes = [m for s in scenes for m in s.meshes]
    trunks = np.zeros((0, 2))
    placement = work.root / scenery_stage.STAGE / "treefx" / "placement.npz"
    if placement.exists():
        with np.load(placement) as t:
            e, n, _ = frame.from_ac(np.asarray(t["pos"], float).reshape(-1, 3))
        trunks = np.column_stack([e, n])
    # The kerbs as the mesh stage built them: none on a roundabout's arc or along a slip ramp.
    built_kerbs = dataclasses.replace(kerbs, k=plan.kerb) if kerbs is not None else None
    road = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"],
                         sec["slope_left"], sec["slope_right"], built_kerbs, clear)
    lo, hi = np.min(c["xy"], axis=0) - 20.0, np.max(c["xy"], axis=0) + 20.0
    over = stub_closures.TopSurface(meshes, frame, [(*lo, *hi)], prefixes=OVER_THE_ROAD)
    built_road = validate.RoadSurface([_physics_node(m) for m in meshes if validate.is_road_mesh(m.name)])

    # Set back from where cars run wide or cut in, a column is out where buildings may be, and on ground of any shape, as a mapped
    # one is at its own place.
    wide = np.flatnonzero(plan.wide["L"] | plan.wide["R"]) if plan.wide is not None else []
    around = [(*c["xy"][i] - WIDE_REACH_M, *c["xy"][i] + WIDE_REACH_M) for i in wide[::5]]
    roofs = stub_closures.TopSurface(meshes, frame, around, prefixes=("BUILDING_",)) if around else None
    reach = street_lights.POLE_REACH_M + 1.0  # further than a mapped column moves
    beside = around + [(e - reach, n - reach, e + reach, n + reach) for e, n in plan.columns[:, 2:4]]
    ground = (stub_closures.TopSurface(meshes, frame, beside, prefixes=stub_closures.GROUND_PREFIXES
                                       + (kerbs_core.FOOTWAY,)) if beside else None)

    # A street that's only drawn on the ground (`core.streets`) has no lamp post in it either.
    streets = stub_closures.TopSurface([m for m in meshes if m.material == grass.BY_KEY[grass.STREET].material], frame,
                                       [(*lo, *hi)])

    def on_road(en):
        x, _, z = np.asarray(frame.to_ac(en[:, 0], en[:, 1], np.zeros(len(en)))).T
        return built_road.covers(np.column_stack([x, z])) | np.isfinite(streets(*en.T))

    lights, missed = street_lights.place(
        plan, road, rings=street_lights.rings_for(rings, plan), trunks=trunks,
        spawns=np.vstack([spawn_xy(r) for r in roads]),
        standing=street_lights.obstacles(meshes + [m for b in boards.values() for m in b.meshes], frame),
        under=(lambda e, n: bool(np.isfinite(over(e, n)))) if len(over.tri) else None, on_road=on_road,
        ground=ground, mouths=mouths, indoors=(lambda en: np.isfinite(roofs(*en.T))) if roofs is not None else None,
        parapets=bridges_core.masks(mesh_stage.built_bridges(work), len(c["s"])),
        poles=street_lights.power_poles(meshes, frame) if len(plan.columns) else ())
    built = street_lights.build(lights, missed, frame)
    work.write_json(STAGE, STREET_LIGHTS, {"version": street_lights.FORMAT_VERSION, **built.stats,
                                           "drawn": built.records(c["s"])})
    log.info("street lights: %d (%d main, %d local), %d with no clear place", built.stats["lights"],
             built.stats["main"], built.stats["local"], missed)
    if not built.meshes:
        return None
    png = out_root / f"{street_lights.TEXTURE}.png"
    street_lights.atlas().image.save(png)
    used = {m.material for m in built.meshes}
    return Scene(frame, built.meshes, {k: v for k, v in street_lights.materials().items() if k in used},
                 textures={street_lights.TEXTURE: str(png)})


def _lights_note(work: WorkDir) -> str:
    """What ATTRIBUTION.txt says of the street lights as placed: nothing where every one is a mapped column."""
    placed = work.read_json(STAGE, STREET_LIGHTS)
    if placed["mapped"] >= placed["lights"]:
        return ""
    return STREET_LIGHTS_PART_LINE if placed["mapped"] else STREET_LIGHTS_LINE


def _unsealed(sec) -> np.ndarray:
    """Whether each station is unsealed; all sealed for a section stage from before surfaces."""
    return sec["unsealed"].astype(bool) if "unsealed" in sec else np.zeros(len(sec["s"]), dtype=bool)


def _dirt(sec) -> np.ndarray:
    """Whether each station is dirt (`section.is_dirt`); none for a section stage from before styles."""
    return sec_core.is_dirt(sec["style"]) if "style" in sec else np.zeros(len(sec["s"]), dtype=bool)


def _unsealed_m(s: np.ndarray, sec) -> float:
    return float(np.diff(s)[_unsealed(sec)[:-1]].sum())


def _surface_stretches(unsealed: np.ndarray, dirt: np.ndarray | None = None) -> list[tuple[int, int]]:
    """(first, last) station of each stretch of one surface class: sealed, gravel or (with `dirt`, a subset of
    `unsealed`) dirt. A change at station i starts a stretch there, as it starts a new chunk of road mesh
    (`mesh.road_chunks`), so the 1GRAVEL_### and 1DIRT_### meshes cover exactly the unsealed stretches."""
    code = unsealed.astype(np.int8) + (np.asarray(dirt, dtype=np.int8) if dirt is not None else 0)
    cuts = [0, *np.flatnonzero(np.diff(code)) + 1, len(unsealed) - 1]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def surface_runs(s: np.ndarray, unsealed: np.ndarray, dirt: np.ndarray | None = None) -> list[dict]:
    """Stretches of one surface class along the road (sealed, unsealed or dirt), for centreline.geojson."""
    def name(i: int) -> str:
        return "dirt" if dirt is not None and dirt[i] else "unsealed" if unsealed[i] else "sealed"

    return [{"from_m": round(float(s[a]), 1), "to_m": round(float(s[b]), 1), "surface_class": name(a)}
            for a, b in _surface_stretches(unsealed, dirt)]


def unsealed_runs(s: np.ndarray, unsealed: np.ndarray, *, reverse: bool = False,
                  dirt: np.ndarray | None = None) -> list[tuple[float, float] | tuple[float, float, float]]:
    """The unsealed stretches as (from, to) metres from a layout's start, in driving order, for its pace hints.
    The reverse layout runs from the centreline's far end, as its RoadModel does. With `dirt`, a dirt stretch is
    (from, to, AI_DIRT_PACE), its own hint (`ai_line.gravel_hints`)."""
    runs = [(float(s[a] - s[0]), float(s[b] - s[0])) + ((AI_DIRT_PACE,) if dirt is not None and dirt[a] else ())
            for a, b in _surface_stretches(unsealed, dirt) if unsealed[a]]
    if not reverse:
        return runs
    total = float(s[-1] - s[0])
    return [(total - r[1], total - r[0], *r[2:]) for r in reversed(runs)]


def _grass_look(work: WorkDir) -> grass.Look:
    """The track's grass look (`grass.LOOKS`), as the mesh stage chose it (`grass.json`): Tasmania's unless it names
    a mainland one."""
    path = work.root / mesh_stage.STAGE / "grass.json"
    key = json.loads(path.read_text(encoding="utf-8")).get("look") if path.exists() else None
    return grass.LOOKS.get(key or "", grass.TASMANIA)


def _grass_months(work: WorkDir) -> list[int] | None:
    """The grass's state in each month, where it follows the game's date (`grass.GroundMap.months`)."""
    path = work.root / mesh_stage.STAGE / "grass.json"
    return json.loads(path.read_text(encoding="utf-8")).get("months") if path.exists() else None


def _write_grass_year(settings: Settings | None, work: WorkDir, ext, look: grass.Look, mats: list[kn5.Kn5Material]) -> str:
    """Write what changes the ground's grass by the game's date (`core.grass_year`): the script and the textures it names,
    drawn once for every track as the KN5s' are. Returns the year as the track shows it, a letter a month (`g`reen,
    `f`ading, `s`traw, or `-` as built), or "" where it's the same all year."""
    year = grass_year.states(look, _grass_months(work))
    was = {m.name: m.textures["txDiffuse"].removesuffix(".dds") for m in mats}
    sets = {k: grass_year.textures(look, k, was) for k in sorted({k for k in year if k is not None})}
    text = grass_year.script(year, sets)
    if text is None:
        return ""
    _write_text(ext / grass_year.SCRIPT_FILE, text, encoding="ascii")
    folder = ext / grass_year.FOLDER
    folder.mkdir()
    soft = {m.name for m in mats if m.alpha_tested or m.blend}
    formats = {texture: "DXT5" if name in soft else "DXT1" for found in sets.values() for name, texture in found.items()}
    for texture, fmt in formats.items():
        (folder / f"{texture}.dds").write_bytes(drawn_once.kept(
            settings, f"{texture}_{fmt}.dds", lambda: textures.to_dds(textures.LIBRARY[texture](), fmt)))
    return "".join("-" if k is None else "gfs"[k] for k in year)


def _write_grass_atlas(settings: Settings | None, ext, look: grass.Look = grass.TASMANIA) -> float:
    """Write the look's Grass FX atlas (`core.grassfx`) next to ext_config.ini; it's the same for every track of a
    look's plants, so it's drawn once for them all (`pipeline.drawn_once`). Returns its size in MB."""
    plants = look.plants or look.key
    atlas = drawn_once.kept(settings, f"grass_fx_atlas_{plants}.dds", lambda: grassfx.atlas_dds(look=plants))
    out = ext / grassfx.FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(atlas)
    return round(len(atlas) / 1e6, 2)


def _tyre_dirt(settings: Settings | None, road: str, verge: str) -> dict[str, str]:
    """`textures.tyre_dirt_colours`, which draws three of the library's textures to find their colours: once for every
    track."""
    return json.loads(drawn_once.kept(settings, f"tyre_dirt_{road}_{verge}.json",
                                      lambda: json.dumps(textures.tyre_dirt_colours(road, verge)).encode()))


def _tree_ground(work: WorkDir, scene: Scene):
    """Heights (AC y) of the ground trees stand on as built, at AC x/z points: the mesh stage's grass and footpaths, NaN
    where neither is. None without a Tree FX list."""
    if not (work.root / scenery_stage.STAGE / "treefx" / "placement.npz").exists():
        return None
    tri = [np.asarray(m.positions, float)[np.asarray(m.triangles)] for m in scene.meshes
           if m.name.startswith(TREE_GROUND) and len(m.triangles)]
    return validate._Cover(np.concatenate(tri)).top if tri else None


def _stand_trunks(scenes: list[Scene], ground) -> None:
    """Every trunk's collider in `scenes` stood on the ground as built (`scenery.stand_trunks`)."""
    if ground is None:
        return
    moved = 0
    for s in scenes:
        s.meshes, n = scenery.stand_trunks(s.meshes, ground)
        moved += n
    if moved:
        log.info("trees: %d trunks stood over %g m from the height data's ground, on the ground as built", moved,
                 scenery.MOVED_M)


def _lighter_trees(work: WorkDir, frame, p: dict, model_height: np.ndarray) -> np.ndarray:
    """Which of the trees `p` (as `placement.npz` has them) the lighter trees keep (`treefx.thinned`)."""
    c, sec = work.arrays(profile_stage.STAGE, "centreline.npz"), work.arrays(section_stage.STAGE, "section.npz")
    e, n, h = frame.from_ac(np.asarray(p["pos"], float))
    xy = np.column_stack([e, n])
    edge, station = scenery.edge_distance(xy, c["xy"], c["heading"], sec["half_left"], sec["half_right"])
    rise = (h - c["z"][station]) / np.maximum(edge, 1.0)
    return treefx.thinned(xy, model_height[p["model"]] * p["size"], edge, rise)


def _write_tree_fx(work: WorkDir, ext, without: list[tuple[float, float]] = (), scene: Scene | None = None, ground=None,
                   settings: Settings | None = None, lighter: bool = False, snow_line: snow.Line | None = None,
                   ) -> tuple[str, int, list[str], list[str]] | None:
    """Copy the 3D tree models into extension/trees and write their list. Returns (list path, trees, models, those of them
    that show snow in winter by `snow_line`, `snow.snowy_trees`). `without`: AC
    x/z of trunks whose colliders were dropped off the road (`_drop_colliders_on_road`): their trees go too. The trees are
    stood on `ground` (`_tree_ground`), as their trunks' colliders are: the scenery stage, which places them on the height
    data, runs beside the mesh stage, which raises and cuts the ground along the road. With the mesh stage's `scene`, the
    bushes are stood on its ground by their whole spread (`_stand_bushes`). `lighter`: the job's lighter trees, fewer away
    from the road (`_lighter_trees`)."""
    fx = work.root / scenery_stage.STAGE / "treefx"
    placement = fx / "placement.npz"
    if not placement.exists():
        return None
    p = dict(np.load(placement))
    if len(without) and len(p["model"]):
        from scipy.spatial import cKDTree

        gap = cKDTree(np.asarray(without, float)).query(p["pos"][:, [0, 2]])[0]
        keep = gap > DROPPED_TREE_M
        for key in ("pos", "model", "angle", "size", "width"):  # `street` isn't written
            p[key] = p[key][keep]
    if ground is not None and len(p["model"]):
        pos = np.array(p["pos"], float)
        stand = ground(pos[:, [0, 2]])
        pos[:, 1] = np.where(np.isfinite(stand), stand, pos[:, 1])
        p["pos"] = pos
    if scene is not None:
        p = _stand_bushes(work, p, scene)
    if not len(p["model"]):
        return None
    names = [str(n) for n in p["names"]]
    if lighter:
        keep = _lighter_trees(work, scene.frame, p, np.array([drawn_once.tree(settings, name).box[0] for name in names]))
        p |= {key: p[key][keep] for key in ("pos", "model", "angle", "size", "width")}
        log.info("lighter trees: %d of %d", int(keep.sum()), len(keep))
    snowy = []
    if snow_line is not None and scene is not None:
        snowy = snow.snowy_trees(snow_line, names, p["model"], np.asarray(p["pos"], float), scene.frame.h0)
    out = ext / "trees"
    out.mkdir()
    for name in names:
        shutil.copyfile(fx / f"{name}.bin", out / f"{name}.bin")
    _write_text(out / "trees.txt", treefx.trees_txt(names, p["model"], p["pos"], p["angle"], p["size"], p["width"]))
    return "trees/trees.txt", int(len(p["model"])), names, snowy


def _stand_bushes(work: WorkDir, p: dict, scene: Scene) -> dict:
    """A Tree FX list with its bushes (`core.shrubs`) stood on the ground as built, and without those on ground too
    steep for them (`shrubs.settle`) or whose spread reaches a fence. Done here because the scenery stage, which places
    them, runs beside the mesh stage, which builds the ground and the fences. Every tree stays as it is."""
    names = [str(n) for n in p["names"]]
    size = {k: treefx.shrub_model(n).box for k, n in enumerate(names) if n in treefx.SHRUBS}
    mine = np.flatnonzero(np.isin(p["model"], list(size)))
    if not len(mine):
        return p
    height, spread = np.array([size[int(k)] for k in p["model"][mine]]).T * p["size"][mine]
    spread = spread * p["width"][mine]
    pos = np.array(p["pos"], float)
    e, n, _ = scene.frame.from_ac(pos[mine])
    ground = mesh_stage._TopNear(scene.meshes, scene.frame, stub_closures.GROUND_PREFIXES)
    down = np.array([treefx.skirt(names[int(k)]) for k in p["model"][mine]])
    z, stays = shrubs.settle(np.column_stack([e, n]), spread, down * height, ground)
    steep = int((~stays).sum())
    path = work.root / mesh_stage.STAGE / mesh_stage.FENCES
    fences = [f["line"] for f in json.loads(path.read_text(encoding="utf-8"))["fences"]] if path.exists() else []
    path = path.with_name(mesh_stage.MAPPED_FENCES)
    fences += json.loads(path.read_text(encoding="utf-8"))["lines"] if path.exists() else []
    fences += [shapely.get_coordinates(line) for line in mesh_stage.field_edge_lines(work)]
    if fences:
        lines = shapely.MultiLineString(fences)
        stays &= shapely.distance(shapely.points(e, n), lines) > spread
    log.info("bushes: %d stand; %d left out on ground too steep, %d against a fence", int(stays.sum()), steep,
             len(mine) - steep - int(stays.sum()))
    pos[mine[stays], 1] = z[stays] - scene.frame.h0
    keep = np.ones(len(pos), bool)
    keep[mine[~stays]] = False
    return p | {"pos": pos[keep]} | {key: p[key][keep] for key in ("model", "angle", "size", "width")}


TREE_GROUND = ("1GRASS", kerbs_core.FOOTWAY)  # what a tree stands on
DROPPED_TREE_M = 0.5  # a tree this near a trunk collider dropped off the road is that trunk's tree


def _physics_node(m) -> dict:
    """A scene mesh as `validate.RoadSurface` reads a KN5's node."""
    return {"class": 2, "name": m.name, "vertices": {"pos": np.asarray(m.positions)},
            "indices": np.asarray(m.triangles).reshape(-1)}


def _drop_colliders_on_road(scenes: list[Scene]) -> list[dict]:
    """`validate.drop_colliders_on_road` over every scene, against the mesh stage's road; each piece dropped logged as a
    warning with its mesh and place (AC x/z, and MGA easting and northing). Returns their records."""
    road = [m for m in scenes[0].meshes if validate.is_road_mesh(m.name)]
    out = []
    for s in scenes:
        s.meshes, dropped = validate.drop_colliders_on_road(s.meshes, road)
        for d in dropped:
            e, n, _ = s.frame.from_ac(np.array([d["x"], d["y"], d["z"]]))
            d |= {"e": round(float(e), 1), "n": round(float(n), 1)}
            log.warning("%s collider dropped: it stood on the road (%s, AC x/z %.1f %.1f, MGA %.1f %.1f)",
                        d["what"], d["mesh"], d["x"], d["z"], d["e"], d["n"])
        out += dropped
    if out:  # the count in one line too, as the build's summary has it (`colliders_dropped`)
        kinds = {}
        for d in out:
            kinds[d["what"]] = kinds.get(d["what"], 0) + 1
        log.info("colliders dropped: %d (%s)", len(out), ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    return out


SIGN_MESHES = ("FURNITURE_", "SIGNAL_", "SIGN_", "PARKING_")


def _trees_crowding_signs(work: WorkDir, scenes: list[Scene]) -> list[tuple[float, float]]:
    """The council street trees too close to a sign or signal, or hiding a speed sign (`street_trees.crowding`): AC x/z
    of each, their trunks' colliders taken out of `scenes`. The scenery and mesh stages run beside each other, so only
    here are both the trees and the signs known."""
    placement = work.root / scenery_stage.STAGE / "treefx" / "placement.npz"
    if not placement.exists():
        return []
    with np.load(placement) as p:
        if "street" not in p or not p["street"].any():
            return []
        trees = np.asarray(p["pos"], float)[p["street"]][:, [0, 2]]
    parts, faces, normals = [], [], []
    for m in (m for s in scenes for m in s.meshes if m.renderable and m.name.startswith(SIGN_MESHES)):
        if m.material in street_lights.PAINT or not len(m.triangles):
            continue
        parts.append(np.asarray(m.positions, float)[:, [0, 2]])
        if m.material == furniture.RETRO_MATERIAL:
            for idx in validate.pieces(m):
                n = np.asarray(m.normals, float)[idx].mean(axis=0)[[0, 2]]
                if np.hypot(*n) > 0.5:
                    faces.append(np.asarray(m.positions, float)[idx].mean(axis=0)[[0, 2]])
                    normals.append(n / np.hypot(*n))
    bad = street_trees.crowding(trees, np.concatenate(parts) if parts else np.zeros((0, 2)), faces, normals)
    out = [(float(x), float(z)) for x, z in trees[bad]]
    if out:
        for s in scenes:
            s.meshes = validate.drop_trunks(s.meshes, np.array(out), DROPPED_TREE_M)
        log.info("street trees: %d left out beside signs and signals", len(out))
    return out


def _fenced(work: WorkDir) -> bool:
    """Whether the mesh stage built any paddock fences of its own (none in a build from before them): a mapped fence has no
    side of the road."""
    path = work.root / mesh_stage.STAGE / mesh_stage.FENCES
    return path.exists() and any(f.get("side") != "" for f in json.loads(path.read_text(encoding="utf-8"))["fences"])


# What ATTRIBUTION.txt says of a track with street lights.
STREET_LIGHTS_LINE = ("The street lights' positions are estimated: they're spaced by a rule along town roads, "
                      "not where the real lights are.")
STREET_LIGHTS_PART_LINE = ("Some of the street lights' positions are estimated: where no real ones are mapped near a "
                           "town road, they're spaced by a rule.")
# And of one with spectators.
SPECTATORS_LINE = ("The spectators are made up: they stand where a rule puts them, not where anyone is known to stand, "
                   "and depict nobody real.")
# And of a race track, where any of its details is a rule's.
RACE_ESTIMATES_LINE = ("Some of the race track's details are estimated: where no open data shows them, they follow "
                       "published circuit standards, not the real place.")

# And of one that crosses an old masonry bridge (`core.stone_arches`).
ARCHES_LINE = ("The stone or brick arches under this road's old bridges are partly estimated: their number, spans and "
               "material are as published or mapped where known, and the piers, rise, heights and stonework aren't "
               "measured.")


# And of one that crosses a timber bridge (`core.timber_bridges`).
TIMBER_LINE = ("The timber bridges on this road are listed as timber by the road authority, and drawn to the common "
               "form in Queensland's maintenance manual: their piers, piles, girders and rails aren't measured.")


# In the description of a track with the lighter trees (`Job.lighter_trees`), which goes by the same name.
LIGHTER_TREES = " With lighter trees, for lower end PCs and VR."
# And of a track with deciduous trees (`treefx.seasons`).
SEASONS_LINE = ("The deciduous trees' autumn colour follows the date set in the game (with CSP's Weather FX on), on "
                "estimated dates. Where no source names a tree's species, whether it's deciduous is estimated too.")


def _fern_note(work: WorkDir) -> tuple:
    """The lines ATTRIBUTION.txt says about the track's tree ferns (`core.ferns.NOTE`); none on a track without any."""
    return ferns.NOTE if (work.root / scenery_stage.STAGE / scenery_stage.FERNS).exists() else ()


def _damp(work: WorkDir) -> dict | None:
    """Where the road is damp, as the scenery stage found it (`core.damp.plan`); None on a road with none."""
    path = work.root / scenery_stage.STAGE / scenery_stage.DAMP
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _damp_runs(doc: dict, s: np.ndarray, unsealed: np.ndarray, dirt: np.ndarray, *, reverse: bool) -> list:
    """The AI's (from, to, pace) over the damp stretches, metres from a layout's start (`core.damp.ai_runs`)."""
    keys = np.where(dirt, "DIRT", np.where(unsealed, "GRAVEL", "ROAD"))
    runs = damp.ai_runs(doc, lambda d: keys[np.clip(np.searchsorted(s, d, side="right") - 1, 0, len(s) - 1)],
                        float(s[-1]))
    return [(float(s[-1]) - b, float(s[-1]) - a, p) for a, b, p in reversed(runs)] if reverse else runs


def _shrub_note(work: WorkDir) -> tuple:
    """The same for its heath, scrub and gorse bushes (`core.shrubs.NOTE`)."""
    return shrubs.NOTE if (work.root / scenery_stage.STAGE / scenery_stage.SHRUBS).exists() else ()


def _farm_note(work: WorkDir) -> tuple:
    """The same for its rows of vines, fruit trees and crops (`core.farm_rows.NOTE`)."""
    return farm_rows.NOTE if (work.root / scenery_stage.STAGE / scenery_stage.FARM_ROWS).exists() else ()


def _parked_note(work: WorkDir) -> tuple:
    """The same for its car parks' bays, its houses' made-up driveways, the cars on both (`core.car_parks.NOTE`,
    `core.house_drives.NOTE`), its sports grounds (`core.sports_grounds.NOTE`), its playgrounds (`core.playgrounds.NOTE`),
    the fences made up between its houses (`core.yard_fences.NOTE`) and their letterboxes (`core.letterboxes.NOTE`), the
    benches and post boxes along it (`core.street_items.NOTE`), and its railway platforms (`core.platforms.NOTE`)."""
    stage = work.root / scenery_stage.STAGE
    parked = (car_parks.NOTE if (stage / scenery_stage.CAR_PARKS).exists() else
              car_parks.CARS_NOTE if (stage / scenery_stage.HOUSE_CARS).exists() else ())
    return (house_drives.NOTE if section_stage.house_drives(work) else ()) + parked + (
        sports_grounds.NOTE if (stage / scenery_stage.SPORTS).exists() else ()) + (
        playgrounds.NOTE if (stage / scenery_stage.PLAYGROUNDS).exists() else ()) + (
        yard_fences.NOTE if section_stage.yard_fences(work) else ()) + (
        letterboxes.NOTE if section_stage.letterboxes(work) else ()) + (
        street_items.NOTE if (work.root / mesh_stage.STAGE / f"{street_items.TEXTURE}.png").exists() else ()) + (
        platforms.NOTE if (work.root / mesh_stage.STAGE / f"{platforms.CONCRETE}.png").exists() else ())


class _FarmGround:
    """What the farm rows (`core.farm_rows`) need of the finished track: the ground as built, the water on it and the
    paddock fences. The scenery stage plans them beside the mesh stage, which builds all three."""

    def __init__(self, work: WorkDir, c, scene: Scene):
        self.stage, self.c, self.frame, self.road = work.root / scenery_stage.STAGE, c, scene.frame, scene.meshes
        self.ground = mesh_stage._TopNear(scene.meshes, scene.frame, ("1GRASS",))
        self.water = mesh_stage._TopNear(scene.meshes, scene.frame, ("WATER", gates_core.FORD_PREFIX))
        path = work.root / mesh_stage.STAGE / mesh_stage.FENCES
        fences = json.loads(path.read_text(encoding="utf-8"))["fences"] if path.exists() else []
        self.fences = [np.asarray(f["line"], float) for f in fences if len(f["line"]) > 1 and f.get("side") != ""]

    def clear(self, xy: np.ndarray) -> np.ndarray:
        return farm_rows.beyond_fences(xy, self.fences, self.c["xy"])

    def drop_orchard_trees(self, scenes: list[Scene]) -> list[tuple[float, float]]:
        """The orchards' trees in water, off the ground as built or on the wrong side of a fence: AC x/z of each, their
        trunks' colliders taken out of `scenes`."""
        placement = self.stage / "treefx" / "placement.npz"
        if not (self.stage / scenery_stage.FARM_ROWS).exists() or not placement.exists():
            return []
        with np.load(placement) as p:
            # An olive or a nut tree is drawn by a model other trees use too: those of its own rows come last.
            planted = json.loads((self.stage / scenery_stage.FARM_ROWS).read_text(encoding="utf-8"))["trees"]
            pos = np.asarray(p["pos"], float)[len(p["pos"]) - planted:]
        if not len(pos):
            return []
        e, n, _ = self.frame.from_ac(pos)
        bad = ~np.isfinite(self.ground(e, n)) | np.isfinite(self.water(e, n)) | ~self.clear(np.column_stack([e, n]))
        out = [(float(x), float(z)) for x, z in pos[bad][:, [0, 2]]]
        if out:
            for s in scenes:
                s.meshes = validate.drop_trunks(s.meshes, np.array(out), DROPPED_TREE_M)
            log.info("orchards: %d of %d trees left out beside water, roads and fences", len(out), planted)
        return out

    def scene(self, sec, out_root, summary: dict) -> Scene | None:
        """The vines, berries and standing crops, or None. A post's collider on the road is dropped, as a tree's is."""
        path = self.stage / scenery_stage.FARM_STRIPS
        if not path.exists():
            return None
        built = farm_rows.build(farm_rows.load(path), self.c, sec, self.frame, self.ground, clear=self.clear,
                                water=self.water)
        if not built.meshes:
            return None
        road = [m for m in self.road if validate.is_road_mesh(m.name)]
        meshes, _ = validate.drop_colliders_on_road(built.meshes, road)
        paths = {}
        for name, image in built.textures.items():
            paths[name] = str(out_root / f"{name}.png")
            image.save(paths[name])
        summary["farm_rows"] = built.stats
        log.info("farm rows built: %s", json.dumps(built.stats))
        return Scene(self.frame, meshes, built.materials, textures=paths)

    def car_parks(self, out_root, summary: dict) -> Scene | None:
        """The car parks' painted bays and parked cars, and the cars on the houses' driveways (`core.car_parks`), or None."""
        found = [p for p in (self.stage / f for f in (scenery_stage.CAR_PARKS, scenery_stage.HOUSE_CARS)) if p.exists()]
        if not found:
            return None
        # Where the region has no ground classes a car park isn't paved, and has no lines.
        hard = {grass.BY_KEY[k].material for k in (grass.PAVED, grass.STREET)}
        paved = mesh_stage._TopNear([m for m in self.road if m.material in hard], self.frame, ("1GRASS",))
        meshes, stats = car_parks.build(car_parks.joined(*map(car_parks.load, found)), self.frame, self.ground, self.water, paved)
        summary["car_parks"] = stats
        log.info("car parks built: %s", json.dumps(stats))
        return self._scene(meshes, car_parks.materials(), out_root)

    def sports_grounds(self, out_root, summary: dict) -> Scene | None:
        """The sports grounds' posts, nets and lines (`core.sports_grounds`), or None."""
        path = self.stage / scenery_stage.SPORTS
        if not path.exists():
            return None
        meshes, stats = sports_grounds.build(sports_grounds.load(path), self.c["xy"], self.frame, self.ground)
        summary["sports_grounds"] = stats
        log.info("sports grounds built: %s", json.dumps(stats))
        return self._scene(meshes, sports_grounds.materials(), out_root)

    def playgrounds(self, out_root, summary: dict) -> Scene | None:
        """The swings, slides and rockers in the playgrounds (`core.playgrounds`), or None."""
        path = self.stage / scenery_stage.PLAYGROUNDS
        if not path.exists():
            return None
        meshes, stats = playgrounds.build(playgrounds.load(path), self.c["xy"], self.frame, self.ground)
        summary["playgrounds"] = stats
        log.info("playgrounds built: %s", json.dumps(stats))
        return self._scene(meshes, playgrounds.materials(), out_root)

    def _scene(self, meshes: list, made: dict, out_root) -> Scene | None:
        """The meshes with those of the materials they use, their textures drawn; None without any."""
        if not meshes:
            return None
        meshes, _ = validate.drop_colliders_on_road(meshes, [m for m in self.road if validate.is_road_mesh(m.name)])
        used, materials, paths = {m.material for m in meshes}, {}, {}
        for name, (material, image) in made.items():
            if name in used:
                materials[name], paths[name] = material, str(out_root / f"{name}.png")
                image.save(paths[name])
        return Scene(self.frame, meshes, materials, textures=paths)


def _write_road_guide(work: WorkDir, track_dir, c, frame, *, closed: bool, start: dict[int, float],
                      finish: dict[int, float]) -> bool:
    """What the on-screen app reads (`core.road_guide`), beside the track's other lists; none on a race track."""
    if not (work.root / mesh_stage.STAGE / mesh_stage.ROAD_GUIDE).exists():
        return False
    first = float(c["s"][0])
    plan = work.read_json(mesh_stage.STAGE, mesh_stage.ROAD_GUIDE)
    points = frame.to_ac(c["xy"][:, 0], c["xy"][:, 1], c["z"])
    start, finish = ({way: first + at for way, at in gates.items()} for gates in (start, finish))
    road_guide.write(track_dir / road_guide.FILE,
                     road_guide.document(plan, points, c["s"], closed=closed, start=start, finish=finish))
    return True


def _write_attribution(track_dir, attributions, title: str, *, power_geojson: bool = False, guided: bool = False,
                       mixes: Sequence[str] = (), osm_note: str = "", side_roads: bool = False, rings: bool = False,
                       access_note: bool = False, fences: bool = False, street_lights: str = "",
                       race_estimates: bool = False, fern_note: tuple = (),
                       shrub_note: tuple = (), farm_note: tuple = (), parked_note: tuple = (), damp_note: tuple = (),
                       surveyed_widths: bool = False, notes: Sequence[str] = ()) -> None:
    """`osm_note` says how the OpenStreetMap data was selected (`osm_roads.selection_note`, ODbL 4.6). `side_roads`:
    the track has side roads' stubs, whose centrelines centreline.geojson holds too; `rings`: and roundabouts' rings
    (`core.roundabouts`). `access_note`: its route uses a track or a forestry, permit or farm road, so it says the real
    roads may be closed (`route_stage.ACCESS_LINE`). `fences`: it has paddock fences (`core.fences`), so it says they're
    an estimate. `street_lights`: what to say of its street lights' places where a rule gives them (`_lights_note`).
    `race_estimates`: a race track with things no source gives (`core.race`'s records marked `estimated`).
    `fern_note`, `shrub_note` and `farm_note`: the lines that say its tree ferns, its bushes and its rows of vines,
    fruit trees and crops are modelled; `parked_note`: its car parks' bays and cars; `damp_note`: and its damp road.
    `mixes`: the kinds of feature combined_data.geojson holds (`core.combined`).
    `surveyed_widths`: a road authority's survey set how wide the lanes are (`core.road_survey`), or a council's road widths
    its streets (`core.kerbs.measured_widths`), which centreline.geojson leaves out.
    `notes`: a line for each thing on the track whose place is partly an estimate."""
    held = ("." if not (side_roads or rings) else ", and those of the side roads' first metres." if not rings
            else ", and those of the roundabouts' rings and the side roads' first metres.")
    lines = [
        f"{title}: Assetto Corsa track generated by mapcreator.",
        "",
        "Data sources:",
        *[f"- {a.line()}" for a in attributions],
        "",
        # CC BY 4.0 (3(a)(1)(B)) and CC BY 3.0 AU (4B) ask for changes to the data to be marked.
        "Changes: mapcreator modified all of the data above to build this track. It was resampled, filtered",
        "and smoothed, and turned into 3D geometry.",
        "",
        "centreline.geojson holds the road centreline, heights and widths used to build this track" + held,
        *(["Its widths are OpenStreetMap's and the road class's alone: the road authority's or council's own, which changed the",
           "width of the road as built, aren't part of that file."] if surveyed_widths else []),
        "It is a derivative of OpenStreetMap data and is available under the Open Database License (ODbL) 1.0",
        "(https://opendatacommons.org/licenses/odbl/1-0/).",
        *(["power.geojson holds the OpenStreetMap power lines used to place this track's towers, poles and wires,",
            "also under the ODbL 1.0."] if power_geojson else []),
        *([f"{road_guide.FILE} holds the road's names, speed limits, school zones and speed cameras for the on-screen app,",
           "also under the ODbL 1.0."] if guided else []),
        *(mixed_lines(mixes) if mixes else []),
        *([osm_note] if osm_note else []),
        *(["", route_stage.ACCESS_LINE] if access_note else []),
        *(["", *notes] if notes else []),
        *(["", "The farm fences are an estimate: they follow the property boundaries beside farmland, and no survey says",
           "where the real ones stand. A gate in one is an estimate too, unless OpenStreetMap has it."] if fences else []),
        *(["", street_lights] if street_lights else []),
        *(["", RACE_ESTIMATES_LINE] if race_estimates else []),
        *(["", *fern_note] if fern_note else []),
        *(["", *shrub_note] if shrub_note else []),
        *(["", *farm_note] if farm_note else []),
        *(["", *parked_note] if parked_note else []),
        *(["", *damp_note] if damp_note else []),
        "",
        "Textures, 3D tree models and building materials are procedurally generated by mapcreator.",
        "This track requires Custom Shaders Patch (CSP), which draws its trees and water. It isn't built to work without it.",
        "",
        "This track is not affiliated with or endorsed by Kunos Simulazioni.",
        "Assetto Corsa is a trademark of its owner.",
        "",
    ]
    _write_text(track_dir / "ATTRIBUTION.txt", "\r\n".join(lines), encoding="utf-8")


def mixed_lines(mixes: Sequence[str]) -> list[str]:
    """What the notes say of combined_data.geojson, by the kinds of thing it holds."""
    return [f"{combined.FILE} holds the lists this track was built from that put OpenStreetMap's data together with",
            f"other sources' ({', '.join(m.replace('_', ' ') for m in mixes)}), also under the ODbL 1.0. Each item names",
            "its sources, whose own licences and credits the file gives."]


def _write_centreline(track_dir, job: Job, c, sec, region, lonlat, attributions, side_roads=(), rings=(),
                      ramps=()) -> None:
    """The route's centreline (ODbL), each side road's stub (`core.stubs`), each roundabout's ring and exits
    (`core.roundabouts`), each slip ramp (`core.ramps`) and each shallow fork's gore stub (`core.forks`) as features of
    their own: OSM-derived geometry the track is built from, as `power.geojson` ships the power lines."""
    step = 5
    idx = np.arange(0, len(c["s"]), step)
    if job.circuit and idx[-1] != len(c["s"]) - 1:  # the line closes
        idx = np.append(idx, len(c["s"]) - 1)
    lon, lat = lonlat.transform(c["xy"][idx, 0], c["xy"][idx, 1])
    # Without what a road authority's survey (`core.road_survey`) or a council's road widths (`core.kerbs.measured_widths`)
    # changed: this file is OpenStreetMap's derivative.
    width = np.asarray(sec["unsurveyed_width"] if "unsurveyed_width" in sec else sec["half_left"] + sec["half_right"])[idx]
    feature = {
        "type": "Feature",
        "geometry": {"type": "LineString",
                     "coordinates": [[round(a, 7), round(b, 7), round(float(h), 2)]
                                     for a, b, h in zip(lon, lat, c["z"][idx])]},
        "properties": {
            "track_id": job.track_id,
            "station_m": [round(float(v), 1) for v in c["s"][idx]],
            "width_m": [round(float(v), 2) for v in width],
            "superelevation": [round(float(v), 4) for v in sec["superelevation"][idx]],
            # Sealed or unsealed, from OSM's `surface` with untagged and short runs settled (core/section.py).
            "surface_runs": surface_runs(c["s"], _unsealed(sec), _dirt(sec)),
            "height_datum": region.height_datum,
            "license": "ODbL-1.0",
            "attribution": "; ".join(a.line() for a in attributions),
        },
    }
    features = [feature]
    for ring in rings:
        r = ring["rows"]
        xy = np.asarray(r["xy"], float)
        lon, lat = lonlat.transform(xy[:, 0], xy[:, 1])
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": [[round(float(a), 7), round(float(b), 7), round(float(h), 2)]
                                         for a, b, h in zip(lon, lat, r["z"])]},
            "properties": {"kind": "roundabout", "name": ring["name"], "highway": ring["highway"],
                           "radius_m": ring["radius_m"], "width_m": ring["width_m"],
                           "surface_class": ring["surface"], "length_m": ring["length_m"], "license": "ODbL-1.0"},
        })
    for st in list(side_roads) + rb_core.exit_stubs(rings):
        r = st["rows"]
        xy = np.asarray(r["xy"], float)
        lon, lat = lonlat.transform(xy[:, 0], xy[:, 1])
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": [[round(float(a), 7), round(float(b), 7), round(float(h), 2)]
                                         for a, b, h in zip(lon, lat, r["z"])]},
            "properties": {"kind": "side_road", "name": st["name"], "highway": st["highway"],
                           "station_m": st["station_m"], "side": st["side"], "width_m": round(st["width_m"], 2),
                           "surface_class": st["surface"], "length_m": st["length_m"], "license": "ODbL-1.0",
                           **({"leaves": st["parent"]} if st.get("parent") else {})},
        })
    for r in ramps:  # from 20 m before its nose to its stub's end
        xy = np.asarray(r["rows"]["xy"], float)
        z = np.asarray(r["rows"]["z"], float)
        lon, lat = lonlat.transform(xy[:, 0], xy[:, 1])
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": [[round(float(a), 7), round(float(b), 7), round(float(h), 2)]
                                         for a, b, h in zip(lon, lat, z)]},
            # A shallow fork's gore stub (`core.forks`) is a side road's, drawn as a ramp is.
            "properties": {"kind": "fork" if r.get("fork") else "ramp", "name": r["name"], "highway": r["highway"],
                           "ramp": r["kind"],
                           "station_m": r["station_m"], "side": r["side"], "width_m": round(r["width_m"], 2),
                           "surface_class": r["surface"], "length_m": r["length_m"], "license": "ODbL-1.0"},
        })
    _write_text(track_dir / "centreline.geojson",
                json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")


def _kerb_arrays(sec) -> dict:
    """`RoadModel.from_arrays`' kerb weights and passing places from section.npz (`core.kerbs`, `core.passing_places`), where
    it has them."""
    return {key: np.asarray(sec[name], float) for key, name in (
        ("kerb_l", "kerb_left"), ("kerb_r", "kerb_right"), ("aside_l", "aside_left"), ("aside_r", "aside_right"))
        if name in sec}
