"""A finished track's work folder made into a level for BeamNG.drive (`docs/beamng.md`).

A build runs this last, where the job asks for a level (`Job.beamng`), and `scripts/beamng_level.py` calls it by hand. It reads
what the mesh, scenery and track stages wrote, so a road, its houses and its trees are the ones the ordinary track has, and it
changes none of that.
"""

from __future__ import annotations

import io
import itertools
import json
import logging
import math
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, lru_cache, partial
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator import cpus, memory, regions
from mapcreator.config import Settings
from mapcreator.core import buildings, combined, crossing_roads, damp, decks, far_ground, gates, grass, grass_year, grassfx, lane_marks, police_car, railways, reach, road_guide, section, signals, snow, sprites, street_lights, textures, treefx, usual_roads, validate
from mapcreator.core.beamng import beds, bus_routes, check, dds, deliveries, drift_zones, escape, fair, formats, freeroam, from_above, from_ac, ground, guard_rails, headroom, loose, narrows, openings, persistent_id, plants, plates, races, rally, road_app, road_map, roadside, runaway, seasons, side_bridges, side_lines, sounds, street_names, timed_runs, traffic_lights, turn_over, water, wire_fences
from mapcreator.core.scene import LocalFrame, Material, Mesh, Scene
from mapcreator.job import Job, Waypoint
from mapcreator.pipeline import beamng_network, beamng_pictures, beamng_roadside, beamng_track, mesh_stage, network, profile_stage, race_track, scenery_stage, section_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import roads as osm_roads

log = logging.getLogger(__name__)

STAGE = "07_beamng"
BESIDE_LEVELS = "gameplay", "ui", "vehicles"  # the folders that a level puts files in outside its own, by the game's rules
TERRAIN = "theTerrain.ter"
TILE_M = 500.0
# What an ordinary track closes its side roads with, and its invisible walls: here a car can turn off and drive on.
LEFT_OUT = ("1WALL", "CLOSURE", "POLICE", "TRACKTAPE", "TRACKMOUTH", "WATER")
OWN, LID = "1GRASS_T", "1GRASS_TUNNEL"  # the track's own ground, and what lies over a tunnel's box
FAR = ("FARGROUND", "HORIZON")  # the scenery stage's country past the track's own ground
WIDE = (OWN, *FAR)  # ground the terrain takes the place of, but for what's outside it
ROAD_MESH = re.compile(r"\dROAD_")  # what a track's road is made of
ROUTE_BRIDGE = re.compile(r"(FURNITURE_)?BRIDGE_\d+(_RAIL)?(\.\d+)?$")  # the barriers on its own bridges
BARRIERS = re.compile(rf"{ROUTE_BRIDGE.pattern}|(1WALL_)?RAIL_")  # and those with its guard rails
# Drawn, and driven through: thin or small things, whose shapes would cost the game more to feel than they're worth.
NOT_FELT = ("FURNITURE", "SIGNAL", "SIGN", "BUSSTOP", "FENCE", "LETTERBOX", "TGSI", "POWER_WIRES", "LANDMARK_FAR", "TRAMWIRE",
            "RAILWIRE", "STREET_ITEMS", "PIT_BOARDS", "BRAKEBOARD", "MARSHAL", "SPORTS_SHEET", "FARM", "STAGEBOARD", "SPECTATORS",
            "KS_START_LIGHT")
# What stops a car at those of them that would: the ordinary track's invisible boxes and posts. `1WALL_SIGN` is signals too.
POSTS = ("1WALL_SIGN", "1WALL_BUSSTOP", "1WALL_PARKING", "1WALL_GATE", "1WALL_SPORTS", "1WALL_PLAYGROUND", "1WALL_PARKED", "1WALL_MARSHAL")
GUARD = "1WALL_RAIL"  # and at a guard rail (`core.beamng.guard_rails`)
# What falls over when a car reaches it, but for the wide and the tall of it (`core.beamng.loose`).
LOOSE = re.compile("SIGN_|LETTERBOX|PARKING|BUSSTOP|STREET_ITEMS|FURNITURE(?!_BRIDGE)")
# What has no place where a side road has an opening (`core.beamng.openings`): what stands there as a whole, and what goes on past it.
STANDS, CUT = ("SIGN_", "1WALL_SIGN", "FURNITURE", "LETTERBOX", "STREET_ITEMS"), ("TGSI", "FENC")
WALLS, SILL_M, BONNET_M = "BUILDING_WALL", 0.3, 1.0  # a house's walls, and between what heights over a road they'd stop a car
# Walls no higher than this, lower than any house's storey, are the gable of an open roof on posts and stay up there. So does a wall of any
# height with less than so many square metres inside it, as one gable by itself or a chimney has.
GABLE_M, INSIDE_M2 = 2.4, 1.0
ROOF_M = 1.6  # a car is this high: a bridge lower than that over a road stops one
BRIDGES = "SIDE_BRIDGE_", "BRIDGE_", "FURNITURE_BRIDGE_", "FOOTBRIDGE_"  # bridges with their barriers and columns
# What holds the power lines up, and the stations' and tram stops' platforms: the track keeps them off its side roads for the first 100 m only.
BESIDE_ROADS = "POWER_TOWERS", "POWER_POLES", "PLATFORM"
PAST_WALL_M = 1.15  # the game's cars need this much from the middle of their lane to one
STRAIGHT_ON = 0.87  # a road goes on as another whose way differs by no more than this cosine, 30 degrees
TIGHT_LANE_M = 2 * PAST_WALL_M  # so a lane beside a step in the ground is no narrower
# Roads that together come to less than this and lead to no other are off the traffic's map. What's joined is no further apart in height.
CUT_OFF_M, JOINED_M = 200.0, 2.5
# A street that ends where another is closed: a two-way one no longer than this has no room to turn round in, and no car turns by more
# than so many degrees to go on.
STUB_M, TURN_DEG = 40.0, 150.0
# No street is steeper than this over its steepest ten metres (Baldwin Street in Dunedin comes to 35 %): one that rises so much more, and
# this far between two of its points, goes up a wall, or from the ground to a deck.
STEEPEST, STEP_M = 0.36, 1.0
KERB_M = 0.5  # no car gets up, or down, as much as this in one metre
# Paint, wear and other marks on the road, a hair over it: driven over without a bump, and drawn from as far as the road is.
MARKS = ("WEAR", "LANES", "STARTLINE", "RACEPAINT", "RUBBER", "ROADFADE", "GROUND_HEMS")
SOLID_PX, SMALL_PX = 1, 150  # the least height on screen, in pixels, a 500 m tile of each is drawn at
LOOSE_PX = 2  # and a post or sign alone: about 450 m away for a guide post
FENCE_PX = 40  # and 40 m of a wire fence: about 700 m away
SOFT = ("grass", "terrain")  # the materials of what's laid that grass may come up through
# The terrain's materials where no grass grows: under the road and all that's paved, under what's loose and a railway's track,
# under a side road, sealed or not (that's only drawn on the ground, and it's the ground a car feels there), and the bed of any
# water. The game's route finder goes by the ground under a road: over grass, the way along the main road counted as half as long again.
UNDER, UNDER_LOOSE, UNDER_SEAL, UNDER_GRAVEL, UNDER_WATER = (
    "under_road", "under_road_gravel", "under_side_road", "under_side_road_gravel", "under_water")
FEELS = {UNDER: "ASPHALT", UNDER_LOOSE: "GRAVEL", UNDER_SEAL: "ASPHALT", UNDER_GRAVEL: "GRAVEL", UNDER_WATER: "DIRT"}
MOWN = "_mown"  # in a material's name: the same ground with no grass, as it is beside a side road, whose tufts would reach over it
YARDS = roadside.YARDS  # the ground between a town's houses past the track's own, mown too: its streets are the side roads
SOFT_MODELS = ("GRASS", "DIRT", "SAND", "SNOW")  # what such a road is painted over: the rest is paved
# How a surface feels under a tyre: the game's own ground models, by what our materials' names begin with.
GROUND_MODELS = (("road", "ASPHALT"), ("pit_asphalt", "ASPHALT"), ("paddock_seal", "ASPHALT"), ("paddock_concrete", "CONCRETE"),
                 ("paddock_gravel", "GRAVEL"), ("paddock_dirt", "DIRT"), ("gravel_trap", "GRAVEL"), ("ripple", "RUMBLE_STRIP"),
                 ("bridge", "CONCRETE"), ("kerb", "CONCRETE"), ("footpath_concrete", "CONCRETE"), ("footpath", "ASPHALT"),
                 ("gravel", "GRAVEL"), ("dirt", "DIRT"), ("terrain_paved", "ASPHALT"), ("terrain_street", "ASPHALT"),
                 ("terrain_gravel", "GRAVEL"), ("terrain_sand", "SAND"), ("terrain_cut", "DIRT"), ("terrain_bare", "DIRT"),
                 ("terrain_forest", "DIRT"), ("terrain", "GRASS"), ("grass", "GRASS"), ("rail", "METAL"))
SNOW_DAY_C = [0, 1, 0.25, -2, 0.5, -4, 0.75, -3, 1, 1]  # pairs of a time of day, 0 at noon, and how warm it is then: an estimate
SNOW_MODEL = "SNOW"  # and of any of them where snow covers most of it (`snow.SHARE`)
# The same for the road's damp stretches (`core.damp.STEPS`), whose grip falls in steps from dry to damp.
DAMP_MODELS = {"DAMPA": "ASPHALT_OLD", "DAMPB": "ASPHALT_WET", "DAMPC": "ASPHALT_WET", "MOISTA": "GRAVEL_WET", "MOISTB": "GRAVEL_WET",
               "MUDDYA": "GRAVEL_WET", "MUDDYB": "GRAVEL_WET"}
PAINT = 190, 226  # a picture's brightness from which whites are drawn in, and what pure white comes to: three quarters sent back
RETRO = ("_retro", "_reflector")  # how the names of what shines back in headlights end: signs, posts' reflectors
# The verges' own grass is greener than most ground beside it, which shows where no tufts stand on the edge between them:
# how far (0 to 1) its colour goes to that ground's, and how much darker the game draws ground. Beside bare or paved ground
# it goes to the pasture's.
VERGE = "grass"
VERGE_LIKE_GROUND, GROUND_SHADE = 0.75, 0.93
GREEN_GROUND = ("terrain", "terrain_tussock", "terrain_woodland", "terrain_rough", "terrain_forest", "terrain_bracken")
ROUGHNESS = (("water", 0.05), ("far_water", 0.05), ("rail", 0.45), ("solar", 0.2), ("wall_office_glass", 0.25),
             ("wall_shopfront", 0.35), ("roof", 0.7), ("power", 0.6))
# As much of the light as a ford's water sends back here. The game gives what's see-through no shadow, and in a wood it was as white as snow.
FORD_LIGHT = 0.25
SHINY = 0.3  # under this roughness what's see-through shines however clear it is, as water does
BOTH_SIDES = ("fence", "power_cable", "farm")

# Side roads drawn and driven by the game's traffic, and how willingly its drivers use them (0 to 1).
SIDE_ROADS = {"motorway": 1.0, "trunk": 1.0, "primary": 1.0, "secondary": 1.0, "tertiary": 0.9, "unclassified": 0.8,
              "residential": 0.8, "living_street": 0.5}
NODE_EVERY_M = 12.0
NODES_APART_M = 0.5  # and no two of them nearer than this
SHORT_M, LEAST_PIECE_M = 5.0, 0.3  # a piece of a side road shorter than this is drawn only where it joins two others, and one than this never
LINES_SEEN_M = [200, 50]  # how far off a side road's lines begin to fade, and over how many metres more, as in the game's own levels
LINE_CLEAR = 215  # how much of a painted line there is, of 255: the asphalt shows through a little
LINES_OFF_M = 3.0  # how far from the edge of a route its lines end, where its mouth's own ground is
DRAWN_M2 = 4000.0, 6000.0  # as much of a road as is drawn as one, on a ground with a post every metre and on a coarser one
OF_ONE_M2 = 0.5e6, 1.0e6  # and as much as is drawn of one material in a level
# A road drawn on the ground lies over those with a greater `renderPriority`: lines over all, and gravel under the asphalt it ends at.
LINES_OVER, SEAL_OVER, LOOSE_OVER = 2, 10, 11
LEAST_LANE_M = 2.7
START_EVERY_M, MOST_STARTS = 3000.0, 6  # how often there's one more place to start along a road, and at most how many
TOP_OVER_M, TOP_OFF_M = 5.0, 300.0  # a road's highest point is one too if it's this far over the others and this far from them, along the road
START_BEFORE_M, ON_ROUTE_M = 40.0, 10.0  # so far before the road that it's called after, which meets the route no further off than this
MOST_LANES = 3  # of a one-way street the game's cars drive in: they obey a traffic light no further aside than a car is long
BESIDE_M = 3.0  # a player this far off a street's seal is still on it, for its name
STOP_OFF_M = 8.0  # a side road this near a stop line is the one it's for
# A speed camera: how far its pole stands off the road, how high it looks from, and its boxes, each a middle and a size, with its
# own y along the road.
POLE_OFF_M, POLE_M, POLE_COLOUR = 1.2, 3.4, (150, 154, 156)
POLE = (((0, 0, 1.5), (0.14, 0.14, 3.2)), ((0, 0, 3.4), (0.42, 0.6, 0.6)))
ONE_STATION_M = 20.0  # petrol pumps this near each other are one station's
LAYOUT_APART_M = 1.5  # a race track's other layout has left a road when its middle is this far from that road's
LAYOUT_LEAST_M = 15  # and a shorter way round something is the same road (its places are 1 m apart)
MARK_M = 30.0  # a race's mark on the map stands this far down the road, clear of the timed run's and the rally stage's
IN_LANE_UP_M = 0.3  # a car stands in its lane from so far over the road
STATION_BY_M = 40.0  # a petrol station this near the road is one to take fuel to
CHASE_MARK_M, RUNAWAY_MARK_M, DELIVERY_MARK_M = 60.0, 90.0, 120.0  # and a police chase's, a runaway's and a delivery's this far
TOWN_KMH, TOWN_MPH = 50.0, 30.0  # the usual limit of a town street, where none is mapped
# A street light at night: how bright (candela), as the game's documentation has one 10 m up, and as bright on the road from a
# lower one; and its cone's inner and outer angles, wide enough for one lamp's light to reach the next's.
LAMP_CD, LAMP_DEG = {"main": 20_000, "local": 7_700}, (60, 140)
LENS_COLOUR, LENS_NITS = (0.85, 0.85, 0.82), 5000.0  # a lamp's lens by day, and how brightly it glows, as the game's own do
LENSES = {*street_lights.LENS.values(), signals.LENS_MATERIAL}  # made on their own, to be lit
SPLIT_EVERY_M, MOST_SPLITS = 2500.0, 9  # a timed run's split times
HOUSE_OFF_M = 1.0  # past a side road's edge, before a house further out than the track's own
TREES_OFF_M = 1.5  # past a side road's edge, before the middle of the first trunk
BESIDE_LAID_M = 5.0  # the track's own ground goes this far from anything laid where a side road runs
TOUCHES_M = 0.1  # and a point of it this near something laid is part of that
EASED = 0.08  # how steeply it comes down to the terrain, past what the land itself does
UNDER_ROAD_M = 0.08  # the terrain under a piece of side road that's a shape of its own is this much lower
AT_END = 0.25  # but only by this part of it at the end of a bridge, or a car went down before it and up again
TRACK_OFF_M = 0.3  # past a side road's edge, before the bed of a railway that it crosses
RAILS_UP_M = 0.02  # and how far its rails stand out of the road
MEETS_M = 10.0  # a junction on the map is at most this far along a side road from where that comes up to the route
APART_M = 3.0  # and one that doesn't meet it there is over or under it if they're this far apart
LEAST_WEDGE_M, MOST_BEND = 0.3, math.radians(120)  # the gap at the outside of a bend that's filled, and the sharpest one
SIDE_GRAVEL = "gravel_side_road"  # and on a gravel road's opening
DRIVEN = ("ROAD", "GRAVEL", "ACCESS", "PADDOCK", "PITLANE", "LINK")  # what of the track's is laid for cars, after its number
SIDE_BRIDGE = "road_side_bridge"  # the asphalt on a side road's own bridge
DRIFT_LINE_M, DRIFT_LINES_M, DRIFT_COLOUR = 0.3, 0.6, (226, 92, 34)  # the paint at a drift zone's ends: how wide, and from line to line
BUS_M = 13.0  # a bus stands at least this far from the road's end
LINE_PIECE_M, LINE_PICTURE_M, LINE_UP_M = 0.4, 2.0, 0.015  # in pieces that follow the road, how long its picture is, and how far over the road
PAINT_OFF_M = 0.3  # it stops this far inside the road's edge
STANDS_M = 1.0  # what's no further than this over the ground or under it stands on it
FAR_OFF_M = 1e6  # a height a post, so no infinity
POSTS_AT_ONCE = 1 << 20  # of the terrain that are levelled together
MOST_KM = 3000.0  # of side roads: a long road through a city has several times that round it, and those furthest off are left out
LEAVES_M, BARRIER_OFF_M = 60.0, 0.5  # so far from where a side road's bridge leaves it, the route's lanes stay clear of its barriers, by this much
CLIMBS_M = 0.4  # a car on a bridge gets over the edge of the next one's deck that's this much higher
IN_THE_WAY_M, ACROSS_M = 0.8, 12.0  # a barrier this near the middle of a side road stands across it, and is in its lanes for as long as this before and after
INTO_LANES_M = 0.5  # and one that comes this far into them from the side takes the paint off whoever's in that lane
SAME_PLACE_M = 1.0  # two ends of a side road no further apart than this along the route meet it at one place
AT_ENDS_M, FILLED_M = 3.0, 1.5  # the ground is level across this near a side road's bridge's end, if that takes no more than so much on top of it
BESIDE_ENDS_M = 15.0  # half as wide as any other road beside it is
ON_DECK_M = 0.2  # a side road whose deck is this far over the ground is on the deck
JOINS_M = 12.0  # a side road's end this near the route's middle joins it there,
MERGES_M, COMES_M = 30.0, 5.0  # and one that comes in beside it no further on than this, the way its last so many metres go
CAR_M = 1.3  # a car on a race's grid stands at least this far from the road's edge, by its middle
WIDEST_HALF_M = 4.0  # half a road of two lanes: a player starts in the middle of the left one, however much wider it is
# The groups of a level's objects, in the order in which the game gets them.
GROUPS = ("terrain", "sky_and_sun", "built", "far", "water", "roads", "street_lights", "traffic_lights", "speed_cameras", "petrol_stations",
          "vegetation", "PlayerDropPoints", drift_zones.FOLDER, bus_routes.GROUP, "sounds", loose.GROUP)


@dataclass
class Level:
    """One level, each file of it written to its folder as it's made: a long road's are over a gigabyte together."""
    name: str
    root: Path  # its folder, `levels/<name>`
    files: set[str] = field(default_factory=set)
    others: set[str] = field(default_factory=set)  # what goes in the zip beside the level, by its whole path there
    materials: dict[str, dict] = field(default_factory=dict)  # folder -> name -> material
    named: set[str] = field(default_factory=set)  # its objects
    groups: set[str] = field(default_factory=set)  # and the groups they're in
    pictures: dict[str, str] = field(default_factory=dict)
    look: seasons.Look = seasons.Look(seasons.Season.SUMMER)
    mirrored: bool = False  # it's made in a mirror, and each file of it turned over (`core.beamng.turn_over`)
    across: float = 0.0  # from its terrain's first post to its last (m)

    def path(self, local: str) -> str:
        return f"/levels/{self.name}/{local}"

    def put(self, local: str, data: bytes | str) -> None:
        formats.write(self.root / local, turn_over.turned(local, data, self.across) if self.mirrored else data)
        self.files.add(local)

    def beside(self, path: str, data: bytes | str) -> None:
        """A file beside the level, by its whole path in the zip."""
        formats.write(self.root.parent.parent / path, turn_over.turned(path, data) if self.mirrored else data)
        self.others.add(path)

    def picture(self, name: str, im: Image.Image, folder: str = "art/textures", kind: str = "color") -> str:
        """What a material calls a picture in the level: `name.kind.png`. It's written the first time it's asked for, as the
        `.dds` the game would make of that (`core.beamng.dds`), or every player would wait for theirs to. `kind`: "color",
        "normal" or "data"."""
        return self._picture(f"{folder}/{name}.{kind}", lambda: [formats.power_of_two(im)], kind)

    def ground_picture(self, name: str, im: Image.Image, kind: str = "color") -> str:
        """The same for one of the ground's, which stays a PNG: the game puts all of a level's together itself."""
        local = f"art/terrains/{name}.{kind}.png"
        if local not in self.files:
            self.put(local, formats.png(im.convert("L" if kind == "data" else "RGB")))
        return self.path(local)

    def cut_out(self, name: str, im: Image.Image, folder: str = "art/textures", uprights: tuple[float, float] | None = None,
                opacity: str = "") -> tuple[str, str]:
        """The two pictures of a cut-out, its colour and its opacity (called `opacity`, or by its own name). Its clear pixels
        take its own colour at every size, and `uprights` stand at every size too, as on an ordinary track."""
        sizes = lru_cache(lambda: list(textures.sizes(formats.power_of_two(im.convert("RGBA")), sprites.solid_fill, uprights)))
        return (self._picture(f"{folder}/{name}.color", sizes, "color"),
                self._picture(f"{folder}/{opacity or f'{name}_o'}.data", lambda: [s.getchannel("A") for s in sizes()], "data"))

    def _picture(self, local: str, sizes: Callable[[], list[Image.Image]], kind: str) -> str:
        if f"{local}.dds" not in self.files:
            self.put(f"{local}.dds", dds.dds(sizes(), kind))
        return self.path(f"{local}.png")

    def material(self, folder: str, made: dict) -> str:
        self.materials.setdefault(folder, {})[made["name"]] = made
        return made["name"]

    def objects(self, group: str, items: list[dict]) -> None:
        """One group of the level's objects, such as "water". A name that's taken gets a number: the game wants
        each once, and a clash nobody foresaw shouldn't cost a visitor their map."""
        for o in items:
            if (name := o["name"]) in self.named:
                o["name"] = next(n for k in itertools.count(2) if (n := f"{name}_no_{k}") not in self.named)
                log.warning("two objects are called %s: one in %s is now %s", name, group, o["name"])
            self.named.add(o["name"])
            o.setdefault("persistentId", persistent_id(self.name, group, o["name"]))
            o["__parent"] = group
        self.put(f"main/MissionGroup/{group}/items.level.json", formats.lines(items))
        self.groups.add(group)

    def list_groups(self) -> None:
        """The two files by which the game finds the groups there are. It knows nothing of one that isn't listed: a road with fences and
        no post or sign had none of its fences, and such a map wasn't built at all."""
        self.put("main/items.level.json", formats.lines([{"class": "SimGroup", "name": "MissionGroup", "persistentId": persistent_id(self.name)}]))
        self.put("main/MissionGroup/items.level.json", formats.lines(
            {"class": "SimGroup", "name": g, "persistentId": persistent_id(self.name, g), "__parent": "MissionGroup"}
            for g in sorted(self.groups, key=lambda g: (GROUPS.index(g) if g in GROUPS else len(GROUPS), g))))


def _first(table: tuple, name: str, otherwise):
    return next((v for key, v in table if name.startswith(key)), otherwise)


@lru_cache(maxsize=64)
def _drawn(texture: str) -> Image.Image:
    return textures.LIBRARY[texture]()


def _picture_of(scene: Scene, texture: str) -> Image.Image:
    if texture in scene.textures:
        with Image.open(scene.textures[texture]) as im:
            return im.copy()
    return _drawn(texture)


def _in_the_sun(im: Image.Image) -> Image.Image:
    """A picture whose whites are as dark as white paint is: the game lights a picture by what it says a surface sends back, and
    one that sends back everything is a glare without shape. The ordinary track's own shading darkens them for itself."""
    from_, to = PAINT
    curve = [round(v if v <= from_ else from_ + (v - from_) * (to - from_) / (255 - from_)) for v in range(256)]
    bands = im.split()
    return Image.merge(im.mode, [b.point(curve) if k < 3 else b for k, b in enumerate(bands)]) if im.mode in ("RGB", "RGBA") else im


def _draw_ahead(scenes: list[Scene]) -> None:
    """The pictures the scenes' materials take from our library, as many at a time as there are processors: about a second
    each."""
    wanted = {m.texture for s in scenes for m in s.materials.values() if m.texture not in s.textures}
    with ThreadPoolExecutor(cpus.count()) as pool:
        list(pool.map(_drawn, sorted(wanted | {"asphalt", "gravel_road_narrow"})))


def _mesh_material(level: Level, scene: Scene, mat: Material, mesh: str = "", snowy: int = snow.BARE) -> str:
    """One of our materials in the level, by its name there. On a damp stretch of road it's one of its own for each step
    of the grip, which the name of its `mesh` says, and so it is for each state of the snow on it (`snowy`)."""
    damp_step = next((k for k in DAMP_MODELS if mesh.startswith(f"1{k}_")), "")
    name = f"{level.name}_{mat.name}{damp_step and '_' + damp_step.lower()}{_snowy(snowy)}"
    if name in level.materials.get("art/shapes/world", {}):
        return name
    im = _picture_of(scene, mat.texture)
    if snowy:
        return level.material("art/shapes/world", formats.material(
            name, level.picture(f"{mat.texture}{_snowy(snowy)}", seasons.snowed(im, mat.name, snowy)),
            ground=_ground_model(mat.name, snowy)))
    if mat.name == gates.WATER_MATERIAL:
        im = Image.merge("RGBA", [b.point([round(v * FORD_LIGHT ** (1 / 2.2)) for v in range(256)]) for b in im.split()[:3]] + [im.getchannel("A")])
    cut = mat.kind != "opaque"
    colour, opacity = level.cut_out(mat.texture, im, uprights=mat.uprights) if cut else (level.picture(mat.texture, _in_the_sun(im)), "")
    return level.material("art/shapes/world", formats.material(
        name, colour, opacity=opacity, roughness=_first(ROUGHNESS, mat.name, 0.9),
        alpha_ref=127 if mat.kind == "alpha_test" else 0, blend=mat.kind == "alpha_blend", shiny=_first(ROUGHNESS, mat.name, 0.9) < SHINY,
        both_sides=cut or mat.name.startswith(BOTH_SIDES), retro=mat.name.endswith(RETRO),
        ground=DAMP_MODELS.get(damp_step) or _first(GROUND_MODELS, mat.name, "")))


def _snowy(state: int) -> str:
    """What the name of a material, or of its picture, ends with under snow."""
    return f"{snow.SUFFIX}{state}" if state else ""


def _ground_model(name: str, snowy: int, otherwise: str = "") -> str:
    return SNOW_MODEL if snowy >= snow.BROKEN else _first(GROUND_MODELS, name, otherwise)


def _lying(level: Level, scene: Scene, part: formats.Part, mat: Material, mesh: str = "") -> list[formats.Part]:
    """A part of a mesh in its material, or in several where some of it is under snow."""
    return [replace(p, material=_mesh_material(level, scene, mat, mesh, state)) for p, state in seasons.lying(
        level.look, part, mat.name if mat.kind == "opaque" else "", far=mesh.startswith(FAR))]


def _part(m, material: str) -> formats.Part:
    return formats.Part(material, from_ac(m.positions), from_ac(m.normals), np.asarray(m.uvs, float), np.asarray(m.triangles))


def _side_roads(roads: list[dict], beside: float):
    """The ground that the side `roads` cover in plan, and as far as `beside` past their edges."""
    clear = shapely.union_all([shapely.buffer(shapely.LineString(np.array(r["nodes"])[:, :2]), r["nodes"][0][3] / 2 + beside)
                               for r in roads if r["name"].startswith("road_")])
    shapely.prepare(clear)
    return clear


def _on_ground(road: dict) -> bool:
    """Whether a road is drawn on the ground, and not on a bridge of its own or the track's."""
    return not road["material"].endswith("_unseen")


def _railway(part: formats.Part, land: Land, streets, steel: bool) -> tuple[formats.Part | None, formats.Part | None]:
    """A railway's track off the side roads (`streets`, in plan), and what lies in them: its rails, let into the road as a real
    level crossing's are. An ordinary track has cars on the ground under it: here they'd meet a step as high as its bed."""
    off, on = ground.parted(part, streets)
    if on is None or not steel:
        return off, None
    pos = np.array(on.pos)
    pos[:, 2] = land.grid.height(land.top, pos) + RAILS_UP_M
    top = shapely.area(shapely.polygons(pos[on.tri][:, :, :2])) > 1e-6  # a rail's sides are nothing when it lies in the road
    return off, replace(on, pos=pos, nrm=np.tile([0.0, 0.0, 1.0], (len(pos), 1)), tri=on.tri[top])


def _through_decks(meshes, found: list[side_bridges.Bridge]) -> shapely.Geometry:
    """In plan, the side roads' bridges that a railway's track stands up through: where the height data has the bridge in it, a line that
    goes under it is as high as its road. What's there of the track is left out."""
    tri = _corners(m for m in meshes if m.name.startswith("RAILWAY") and not m.material.startswith(railways.FLUSH))
    middles, out = shapely.points(tri[:, :, :2].mean(axis=1)), []
    tree = shapely.STRtree(middles)
    for b in found:
        line = shapely.LineString(b.line)
        at = tree.query(deck := shapely.buffer(line, b.width / 2 + side_bridges.BESIDE_M, cap_style="flat"), predicate="intersects")
        over = tri[at, :, 2] - np.interp(shapely.line_locate_point(line, middles[at]), b.s, b.top)[:, None]
        if ((over.max(axis=1) > RAILS_UP_M) & (over.min(axis=1) < ROOF_M)).any():
            out.append(deck)
    return shapely.union_all(out)


def _verge_parts(level: Level, scene: Scene, part: formats.Part, grid: ground.Grid, beside: np.ndarray, names: list[str]) -> list[formats.Part]:
    """A piece of verge as one part for each kind of ground beside it, its grass coloured towards that ground's. `beside`:
    the nearest ground at every post, as an index into `names`."""
    at = np.round((part.pos[part.tri].mean(axis=1)[:, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int).clip(0, grid.size - 1)
    kind, out = beside[at[:, 1], at[:, 0]], []
    for k in np.unique(kind):
        name = names[k] if k < len(names) and names[k] in GREEN_GROUND else GREEN_GROUND[0]
        used, tri = np.unique(part.tri[kind == k], return_inverse=True)
        piece = formats.Part("", part.pos[used], part.nrm[used], part.uv[used], tri.reshape(-1, 3))
        out += [replace(p, material=_verge_material(level, scene, name, state)) for p, state in seasons.lying(level.look, piece, VERGE)]
    return out


def _verge_material(level: Level, scene: Scene, ground_name: str, snowy: int = snow.BARE) -> str:
    name = f"{level.name}_{VERGE}_by_{ground_name}{_snowy(snowy)}"
    if name in level.materials.get("art/shapes/world", {}):
        return name
    im = _picture_of(scene, scene.materials[VERGE].texture).convert("RGB")
    texture = scene.materials[ground_name].texture if ground_name in scene.materials else grass.BY_MATERIAL[ground_name].texture
    want = np.array(textures.mean_colour(_picture_of(scene, texture).convert("RGB"))) * GROUND_SHADE
    tint = 1 + VERGE_LIKE_GROUND * (want / np.maximum(textures.mean_colour(im), 1) - 1)
    im = Image.fromarray(np.clip(np.asarray(im, float) * tint, 0, 255).round().astype(np.uint8))
    if snowy:
        im = seasons.snowed(im, VERGE, snowy)
    return level.material("art/shapes/world", formats.material(
        name, level.picture(f"{VERGE}_by_{ground_name}{_snowy(snowy)}", im), ground=_ground_model(VERGE, snowy)))


def _joined(parts: list[formats.Part]) -> formats.Part:
    at = np.cumsum([0] + [len(p.pos) for p in parts])
    return formats.Part(parts[0].material, *(np.concatenate([getattr(p, k) for p in parts]) for k in ("pos", "nrm", "uv")),
                        np.concatenate([p.tri + n for p, n in zip(parts, at)]))


def _tiles(parts: list[formats.Part], tile_m: float) -> dict[tuple[int, int], list[formats.Part]]:
    """The parts cut into squares, each triangle in the one its middle is in."""
    out: dict[tuple[int, int], list[formats.Part]] = {}
    by_material: dict[str, list[formats.Part]] = {}
    for p in parts:
        by_material.setdefault(p.material, []).append(p)
    for same in by_material.values():
        p = _joined(same)
        tile = np.floor(p.pos[p.tri].mean(axis=1)[:, :2] / tile_m).astype(int)
        for key in np.unique(tile, axis=0):
            used, tri = np.unique(p.tri[(tile == key).all(axis=1)], return_inverse=True)
            out.setdefault((int(key[0]), int(key[1])), []).append(
                formats.Part(p.material, p.pos[used], p.nrm[used], p.uv[used], tri.reshape(-1, 3)))
    return out


def _statics(level: Level, kind: str, parts: list[formats.Part], *, felt: bool, px: int, tile_m: float = TILE_M,
             posts: list[formats.Part] = (), drawn_on: bool = False) -> list[dict]:
    """Shapes for `parts`, one a square of the map, and the objects that stand them there. `posts`: what a car feels of them
    instead, in the shape of the square they're in, or of the nearest that has one. `drawn_on`: whether a side road shows on them."""
    out, tiles, stops = [], _tiles(parts, tile_m), {}
    if posts:
        grey = Image.new("RGB", (16, 16), POLE_COLOUR)
        metal = level.material("art/shapes/world", formats.material(f"{level.name}_posts", level.picture("posts", grey), ground="METAL"))
    for key, mine in _tiles(posts, tile_m).items():
        if tiles:
            stops.setdefault(min(tiles, key=lambda k: (math.dist(k, key), k)), []).extend(mine)
    for (i, j), mine in sorted(tiles.items()):
        at = np.array([(i + 0.5) * tile_m, (j + 0.5) * tile_m, 0.0])
        name, stop = f"{kind}_{i}_{j}".replace("-", "m"), stops.get((i, j))
        for p in (*mine, *(stop or ())):
            p.pos = p.pos - at
        level.put(f"art/shapes/world/{name}.dae", formats.dae(
            [(px, mine)], collision=replace(_joined(stop), material=metal) if stop else None))
        collision = {"collisionType": "Visible Mesh Final"} if felt else {} if stop else {"collisionType": "None"}
        out.append({"class": "TSStatic", "name": name, "position": formats.rounded(at), "rotationMatrix": formats.turned(0),
                    "scale": [1, 1, 1], "shapeName": level.path(f"art/shapes/world/{name}.dae"), **collision,
                    "decalType": "Visible Mesh Final" if drawn_on else "None", "useInstanceRenderData": False})
    return out


def _drawn_water(level: Level, parts: list[formats.Part]) -> list[dict]:
    """The water that's only a picture. As `water` its first square was called `water_0_0`, and so is the game's own water for the
    track's first pond: such a map wasn't built at all."""
    return _statics(level, "drawn_water", parts, felt=False, px=1, tile_m=2_000.0)


def _loose(level: Level, fallen: list[loose.Thing], kinds: list[loose.Kind], fences: wire_fences.Fences | None, lying: Callable) -> list[dict]:
    """The posts, signs and wire fences that fall over, a shape a kind or a piece, and the script that lays them down. `lying`: a
    fence's part in its material."""
    def shape(k: int | str, group: str = loose.GROUP) -> str:
        return f"art/shapes/{loose.GROUP}/{group}_{k}.dae"

    def of_fence(k: int | str) -> str:
        return level.path(shape(k, wire_fences.GROUP))

    for k, kind in enumerate(kinds):
        level.put(shape(k), formats.dae([(LOOSE_PX, kind.parts)]))
    for k, part in (*enumerate(fences.parts), *wire_fences.shapes().items()) if fences else ():
        level.put(shape(k, wire_fences.GROUP), formats.dae([(LOOSE_PX if isinstance(k, str) else FENCE_PX, lying(part))]))
    level.put(loose.FILE, loose.listed(fallen, kinds, wire_fences.listed(fences, of_fence) if fences else None))
    level.put(loose.SCRIPT_FILE, loose.script(level.name))
    return loose.objects(fallen, lambda k: level.path(shape(k))) + (wire_fences.objects(fences, of_fence, of_fence) if fences else [])


# -- the ground ----------------------------------------------------------------------

def _corners(meshes) -> np.ndarray:
    tri = [from_ac(np.asarray(m.positions, float))[np.asarray(m.triangles)] for m in meshes if len(m.triangles)]
    return np.concatenate(tri) if tri else np.zeros((0, 3, 3))


def _height_data(dem, road: np.ndarray, frame, grid: ground.Grid) -> np.ndarray:
    """The height data at every post (level z). Data coarser than the posts is read twice in each of its own cells, and is straight
    between. `road`: the route in the region's coordinates. A country's heights come from the source that covers its road: chosen for
    each line across the map, the last one's stood for the whole of it, which off a coast was the coarsest there is."""
    across = np.arange(grid.x0, grid.x0 + grid.side + 1, 250.0) + frame.e0
    dem.load_corridor(road, 300.0)
    more = getattr(dem, "reach", dem.load_corridor)
    for y in np.arange(grid.y0, grid.y0 + grid.side + 1, 500.0) + frame.n0:
        more(np.column_stack([across, np.full(len(across), y)]), 300.0)
    dem.load_corridor(road, 300.0)  # what a source goes by its line for, such as how far it lies from its place, is the road's again
    skip = max(int(getattr(dem, "resolution_m", 0.0) / 2 / grid.cell), 1)
    read = ground.Grid(grid.x0, grid.y0, grid.cell * skip, (grid.size - 1) // skip + 2) if skip > 1 else grid
    z, sample = np.empty((read.size, read.size), np.float32), getattr(dem, "sample_map", dem.sample)
    for at in range(0, read.size, 256):
        x, y = read.points(slice(at, at + 256))
        z[at:at + 256] = sample(x + frame.e0, y + frame.n0) - frame.h0
    return ground.between(z, skip, grid.size) if skip > 1 else z


@dataclass
class Land:
    """What a level's land came to, for what's stood on it."""
    grid: ground.Grid
    block: dict  # the terrain's object
    z: np.ndarray  # its heights
    names: list[str]  # its materials
    beside: np.ndarray  # the nearest ground's at every post, under the road too, as an index into `names`
    top: np.ndarray  # the heights of what's seen there: the track's own ground's, where that lies over the terrain
    over: dict[str, np.ndarray]  # by mesh, which triangles of the track's own ground lie over the terrain
    ends: np.ndarray  # the corners where they end (`ground.corners`)
    covered: np.ndarray  # the squares they touch
    water: np.ndarray  # the height of its ponds, rivers and lakes, NaN where there's none
    sea: float | None = None  # how high the sea stands (`_sea`)
    of_sea: frozenset[str] = frozenset()  # the names of the track's meshes that are part of it
    lakes: np.ndarray | None = None  # which of the far ground's lakes each post is in, by number (`ground.far_lakes`)


def _own_ground(land: Land, m) -> np.ndarray:
    """The triangles of one of the track's own ground's meshes as the level has them: those over the terrain, and down on it at their edge."""
    part = ground.dipped(land.grid, land.z, _part(m, ""), land.over[m.name], land.ends)
    return part.pos[part.tri]


def _own(m) -> bool:
    return m.name.startswith(OWN) and not m.name.startswith(LID)


def _laid(m) -> bool:
    """Whether a mesh is laid on the ground: what a car drives on in the ordinary track, by its number there, and kerbs and
    gravel traps, whose number is on an unseen mesh of their own."""
    return m.renderable and not _own(m) and (
        m.name.startswith(("KERB", "PATCH")) or m.name[:1].isdigit() and not m.name.startswith("1WALL"))


def _driven(m) -> bool:
    """Whether something laid is a road, or anything else that's there for cars."""
    return m.name[1:].startswith(DRIVEN) and not m.material.startswith(("kerb", "footpath"))


def _laid_over(grid: ground.Grid, own: list, laid: np.ndarray, side: beds.Beds | None = None) -> dict[str, np.ndarray]:
    """Which triangles of the track's own ground lie over the terrain: those near anything laid (`ground.OWN_GROUND_M`),
    inside the terrain. Along the roads `side` only those right beside it, as it's the terrain that's levelled under them."""
    reach = ground.OWN_GROUND_M.get(grid.cell, 0.0)
    if not reach or not len(laid):
        return {}
    near = cKDTree(np.unique(np.round(laid[:, :, :2].reshape(-1, 2)), axis=0))
    along = cKDTree(side.xy) if side is not None and len(side.xy) else None
    out = {}
    for m in own:
        if len(m.triangles):
            tri = _corners([m])
            use = grid.inside(tri).all(axis=1)
            middles, most = tri[use].mean(axis=1)[:, :2], np.full(int(use.sum()), reach)
            if along is not None:
                wide = float(side.half.max()) + grid.cell + beds.REACH_M
                # What touches it stays, however far its other corners are. It's known to the metre here.
                clear = near.query(tri[use][:, :, :2].reshape(-1, 2), workers=cpus.count())[0].reshape(-1, 3).min(axis=1) > math.sqrt(0.5) + TOUCHES_M
                most[clear & (along.query(middles, distance_upper_bound=wide, workers=cpus.count())[0] < wide)] = BESIDE_LAID_M
            use[use] = near.query(middles, workers=cpus.count())[0] < most
            out[m.name] = use
    return out


UNDERSIDE = re.compile(r"BRIDGE_\d+_U(_\w+)?")  # the underside of the open part of a bridge that the road is on (`core.bridges`)
SEA_M, SEA_M2 = 1.5, 20_000.0  # level water this low over the sea, and this large, is the sea (as `core.water` has it)
SEA_NEAR_M = 0.3  # other water this little higher or lower than the sea is part of it
SEA_FAR_M, SEA_OVER_M = 1.5, 0.15  # the far country's sea is this near it, and lies this far under
SEA_CLEAR_M, SEA_SHARE = 0.2, 0.02  # the sea has no end: only where the road is this far over it, and this little dry ground isn't
WET_M = 0.05  # ground this far under water is its bed
CAUSEWAY_M = 6.0  # a lake keeps this far from a side road's edge, or a post of the terrain
HELD, LAKE_HELD = 0.8, 0.97  # a pond, or a lake, of which the game's own water holds less than this is drawn as the ordinary track's


def _ponds(scene: Scene) -> list:
    return [m for m in scene.meshes if m.name.startswith("WATER") and len(m.triangles)]


def _level(m) -> bool:
    return np.ptp(m.positions[:, 1]) < water.FLAT_M


def _sea(scene: Scene, far: Scene, laid: np.ndarray, built: np.ndarray, ponds: np.ndarray) -> tuple[float | None, set[str]]:
    """How high the sea stands, and the names of the track's meshes that are part of it; none where the game's own, which has no
    end, would come over what isn't the sea."""
    heights = {m.name: float(m.positions[:, 1].mean()) for m in _ponds(scene) if _level(m)}
    tri = {m.name: _corners([m]) for m in _ponds(scene) if heights.get(m.name, np.inf) + scene.frame.h0 <= SEA_M}
    sizes = {n: float(np.abs(np.linalg.det(t[:, 1:, :2] - t[:, :1, :2])).sum() / 2) for n, t in tri.items()}
    seas = [n for n, area in sizes.items() if area >= SEA_M2]
    if not seas:
        return None, set()
    top = heights[max(seas, key=sizes.get)]
    mine = {n for n, z in heights.items() if abs(z - top) <= SEA_NEAR_M}
    # The far country has the sea's surface too, as its own data has it: under this one.
    past = _corners(m for m in far.meshes if m.name.startswith(FAR) and m.material == far_ground.WATER)[..., 2].ravel()
    past = past[np.abs(past - top) < SEA_FAR_M]
    if len(past):
        top = max(top, float(np.median(past)) + SEA_OVER_M)
    # Everywhere lower than this comes under water: never the road, and hardly any of the track's own dry ground.
    dry = np.isfinite(built) & ~np.isfinite(ponds)
    if len(laid) and laid[..., 2].min() <= top + SEA_CLEAR_M or (built[dry] < top).sum() > SEA_SHARE * dry.sum():
        return None, set()
    return top, mine


def _in(region: shapely.Geometry, xy: np.ndarray) -> np.ndarray:
    return shapely.contains_xy(region, xy[:, 0], xy[:, 1])


def _waters(scene: Scene, land: Land, on_land: Callable[[float], shapely.Geometry] | None = None) -> tuple[list[dict], set[str]]:
    """The game's own water for the track's, and the names of the track's meshes it stands in for. `on_land`: where the side roads
    run on the ground, for no water to go over one."""
    grid = land.grid
    own = _corners(m for m in scene.meshes if _own(m))
    own_from, own_to = own[..., :2].min(axis=1), own[..., :2].max(axis=1)
    out, done = [] if land.sea is None else [water.sea("sea", land.sea)], set(land.of_sea)

    # Each water of the terrain's as one, with the whole of its lake.
    roads = None
    if on_land is not None:
        shapely.prepare(region := on_land(0.0))
        roads = partial(_in, region)
    names, _ = ndimage.label(np.isfinite(land.water), np.ones((3, 3)))
    found, seen, held_to = ndimage.find_objects(names), set(), set()

    def look(tri: np.ndarray, top: float) -> tuple[ground.Grid, np.ndarray, np.ndarray, tuple[int, int]] | None:
        """A level water and the ground round it, on a grid of its own, and which one it is; nothing for one seen already."""
        mine = names * np.isfinite(ground.rasterise(grid, tri)[0])
        k = int(np.bincount(mine[mine > 0]).argmax()) if mine.any() else 0
        this = k, round(top / water.FLAT_M)  # two at different heights may touch
        if this in seen:
            return None
        corners = tri.reshape(-1, 3)
        if k:
            seen.add(this)
            rows, cols = found[k - 1]
            corners = np.vstack([corners, [[grid.x0 + c * grid.cell, grid.y0 + r * grid.cell, top] for r, c in
                                           ((rows.start, cols.start), (rows.stop, cols.stop))]])
        near = water.around(corners)
        xy = np.stack(near.points(), axis=-1)
        surface, round_it = ground.rasterise(near, tri)[0], grid.height(land.z, xy)
        if k:
            i, j = (np.round((xy[..., a] - o) / grid.cell).astype(int).clip(0, grid.size - 1) for a, o in ((1, grid.y0), (0, grid.x0)))
            surface = np.where((names[i, j] == k) & (np.abs(land.water[i, j] - top) < water.FLAT_M), top, surface)
        if grid.cell > 1:  # its shore is in the track's own ground, where that lies over the terrain
            lo, hi = (near.x0, near.y0), (near.x0 + near.side, near.y0 + near.side)
            some = own[((own_to >= lo) & (own_from <= hi)).all(axis=1)]
            mine = ground.rasterise(near, some)[0]
            round_it = np.where(np.isfinite(mine), mine, round_it)
        return near, surface, round_it, this

    level_at = {m.name: float(m.positions[:, 1].mean()) for m in _ponds(scene) if _level(m)}
    meshes = [(m.name, _corners([m])) for m in _ponds(scene)]
    bays: dict[int, set[str]] = {}  # the track's waters that were filled up to one of the far ground's lakes
    for n, tri in meshes:
        name = n.lower()
        if n in done or not grid.inside(tri).all():  # past the terrain there's only the track's own ground, with its own water
            continue
        if land.lakes is not None and n in level_at and (lake := land.lakes[np.isfinite(ground.rasterise(grid, tri)[0])].max(initial=0)):
            bays.setdefault(int(lake), set()).add(n)
            continue
        if n in level_at:
            seen_to = look(tri, level_at[n])
            blocks, lines, held = ([], [], 1.0) if seen_to is None else water.ponds(*seen_to[:3], roads)
            kind = water.still(seen_to[1], seen_to[0].cell) if seen_to else water.POND
            if held >= (LAKE_HELD if kind == water.LAKE else HELD):
                held_to |= {seen_to[3]} if seen_to else set()
                out += [water.block(f"{name}_{k}", b, kind) for k, b in enumerate(blocks)]
                out += [o for k, line in enumerate(lines) for o in water.river(f"{name}_shore_{k}", line, kind)]
                done.add(n)
        elif lines := water.ribbons(tri):
            out += [o for k, line in enumerate(lines) for o in water.river(f"{name}_{k}", water.widened(line), water.RIVER)]
            done.add(n)
    # The far ground's lakes, but for those that one of the track's own waters goes on into.
    for n, (rows, cols) in enumerate(ndimage.find_objects(land.lakes) if land.lakes is not None else [], 1):
        here = land.lakes[rows, cols] == n
        top = float(land.water[rows, cols][here][0])
        if land.sea is not None and abs(top - land.sea) <= water.FLAT_M:  # a bay of the sea, whose plane has no end
            done |= bays.get(n, set())
            continue
        if (int(names[rows, cols][here][0]), round(top / water.FLAT_M)) in held_to:
            continue
        near = water.around(np.array([[grid.x0 + c * grid.cell, grid.y0 + r * grid.cell] for r, c in ((rows.start, cols.start), (rows.stop, cols.stop))]))
        xy = np.stack(near.points(), axis=-1)
        i, j = (np.round((xy[..., a] - o) / grid.cell).astype(int).clip(0, grid.size - 1) for a, o in ((1, grid.y0), (0, grid.x0)))
        # A large one is looked at in squares many metres across, and the lowest dry land in each is what counts: a cutting is narrow.
        wet, round_it = land.lakes[i, j] == n, grid.height(land.z, xy)
        if (many := int(np.ceil(near.cell / grid.cell))) > 1:
            part = tuple(slice(max(int(a.min()) - many, 0), int(a.max()) + many + 1) for a in (i, j))
            lowest = ndimage.minimum_filter(np.where(np.isfinite(land.water[part]), np.inf, land.top[part]), many)
            lowest = lowest[i - part[0].start, j - part[1].start]
            round_it = np.where(wet | ~np.isfinite(lowest), round_it, lowest)
        blocks, lines, held = water.ponds(near, np.where(wet, top, np.nan), round_it, roads)
        if held >= HELD:
            out += [water.block(f"lake_{n}_{k}", b, water.LAKE) for k, b in enumerate(blocks)]
            out += [o for k, line in enumerate(lines) for o in water.river(f"lake_{n}_r{k}", line, water.LAKE)]
            done |= bays.get(n, set())
    return out, done


def _terrain(level: Level, grid: ground.Grid, dem, road: np.ndarray, scene: Scene, far: Scene, side_of: Callable[[np.ndarray, np.ndarray], beds.Beds] | None = None,
             on_land: Callable[[float], shapely.Geometry] | None = None) -> Land:
    """The terrain block, its files and materials. `dem` is read for a level with a height every metre: past the track's own
    ground a coarser one has the far ground's heights. It's levelled across under the side roads: `side_of` has those that
    lie on ground of such heights, given how high the water stands too. `on_land`: where they run on the ground, for a lake to leave
    them dry."""
    own = [m for m in scene.meshes if _own(m)]
    built, _ = ground.rasterise(grid, ground.without_slivers(_corners(own)))
    over = [m for m in scene.meshes if _laid(m)]
    laid_on = _corners(over)
    laid, _ = ground.rasterise(grid, laid_on)
    laid = ground.under_spans(grid, laid, laid_on, _corners(m for m in scene.meshes if UNDERSIDE.fullmatch(m.name)), built)
    ponds, _ = ground.rasterise(grid, _corners(_ponds(scene)))
    sea, of_sea = _sea(scene, far, laid_on, built, ponds)
    level_ones = np.isfinite(ground.rasterise(grid, _corners(m for m in _ponds(scene) if _level(m)))[0])
    in_sea = np.isfinite(ground.rasterise(grid, _corners(m for m in _ponds(scene) if m.name in of_sea))[0])
    ponds, off = np.where(in_sea, sea or 0.0, ponds), np.where(in_sea, SEA_FAR_M, ground.LAKE_OFF_M)
    holes = ground.squares(grid, _corners(m for m in over if m.name.startswith(LID)))
    mine, covered, ends = {}, np.zeros_like(holes), np.zeros(0, complex)

    lakes = None
    far_water = _corners(m for m in far.meshes if m.name.startswith(FAR) and m.material == far_ground.WATER)

    def beyond() -> np.ndarray:
        return ground.rasterise(grid, _corners(m for m in far.meshes if m.name.startswith(FAR)))[0]

    def beside_roads(m: float) -> Callable[[np.ndarray], np.ndarray]:
        """Tells which of some posts a side road on the ground covers, or comes as near to as `m` or the next post."""
        @cache
        def region() -> shapely.Geometry:  # a city's takes seconds
            shapely.prepare(made := on_land(max(m, grid.cell)))
            return made

        def at(on: np.ndarray) -> np.ndarray:
            rows, cols = np.nonzero(on)
            if on_land is None or not len(rows):
                return np.zeros(len(rows), bool)
            return shapely.contains_xy(region(), grid.x0 + cols * grid.cell, grid.y0 + rows * grid.cell)
        return at

    def with_lakes(data: np.ndarray, ponds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """The track's ponds with the whole of their lakes, the heights round those, and which of the far ground's each post is in."""
        ponds = ground.whole_lakes(grid, data, ponds, level_ones, off, np.isfinite(built))
        there = np.isfinite(ground.rasterise(grid, far_water)[0]) if len(far_water) else np.zeros(ponds.shape, bool)
        there &= ~np.isfinite(ponds) & ~np.isfinite(built)
        if not there.any():
            return ponds, data, None
        side_road_at = beside_roads(CAUSEWAY_M)
        dry = np.zeros(there.shape, bool)
        dry[there] = side_road_at(there)
        return ground.far_lakes(grid, data, ponds, level_ones | in_sea, there, np.isfinite(built), sea, dry,
                                lambda on: bool((on & np.isfinite(laid)).any() or side_road_at(on).any()))

    if grid.cell == 1:
        try:
            data = _height_data(dem, road, scene.frame, grid)
        except Exception as e:  # noqa: BLE001 - land past the track's own, which the far ground has too, more coarsely
            log.warning("no height data past the track's own ground (%s: %s); the far ground's instead", type(e).__name__, e)
            data = ground.joined(built, beyond(), grid.cell)
        ponds, data, lakes = with_lakes(ground.filled(np.where(np.isfinite(data), data, built)).astype(np.float32), ponds)
        dry, up = ground.causeways(np.where(np.isfinite(built), built, data), ponds, sea, ~np.isfinite(ground.under_decks(laid, built)), beside_roads(0))
        ponds = np.where(dry, np.nan, ponds)
        z = ground.heights(grid, data, built, laid, ponds)
        top = z = np.where(dry, np.maximum(z, up), z)
        if side_of is not None:
            top = z = _levelled(grid, z, side_of(z, ground.under_water(z, ponds, sea)), np.isfinite(laid) | np.isfinite(ponds) | holes, [scene, far], laid=laid_on)
        z = ground.sunk(grid, z, laid_on, np.full(len(laid_on), ground.UNDER_M[0] / 2), holes)
    else:
        flat = ground.under_decks(laid, built)
        z = ground.joined(np.where(np.isfinite(flat), flat, built), beyond(), grid.cell)
        ponds, z, lakes = with_lakes(z, ponds)
        low, (dry, z) = z, ground.causeways(z, ponds, sea, ~np.isfinite(flat), beside_roads(0))
        if dry.any():  # and so does the track's own ground there, but where it meets what's laid
            up = np.where(ndimage.binary_dilation(np.isfinite(flat), np.ones((3, 3), bool)), 0, z - low)
            for m in own:
                _lift(m, grid.height(up, at := from_ac(m.positions)) * grid.inside(at))
        ponds, side = np.where(dry, np.nan, ponds), None
        if side_of is not None:  # a bridge over water has to know that there's no ground at the water's height
            side = side_of(ground.dug(grid, z, ponds, ground.wet(ponds, built) & ~np.isfinite(laid)), ground.under_water(z, ponds, sea))
        mine = _laid_over(grid, own, laid_on, side)
        own_on = np.concatenate([_corners([m])[mine[m.name]] for m in own if m.name in mine])
        covered = ground.squares(grid, own_on)
        # The track's own ground has a shallow bed, which is all there is where it lies over the terrain: past it, it's dug.
        top = z = ground.dug(grid, z, ponds, ground.wet(ponds, built) & ~np.isfinite(ground.rasterise(grid, own_on)[0]) & ~np.isfinite(laid))
        if side is not None:
            still = np.isfinite(laid) | np.isfinite(ponds) | ndimage.binary_dilation(holes, np.ones((3, 3), bool))
            top = z = _levelled(grid, z, side, still, [scene, far], [m for m in own if m.name in mine], laid_on)
            own_on = np.concatenate([_corners([m])[mine[m.name]] for m in own if m.name in mine])
        ends = np.unique(ground.corners(np.concatenate([_corners([m])[~mine[m.name]] for m in own if m.name in mine])))
        z = ground.sunk(grid, z, np.concatenate([laid_on, own_on]),
                        np.repeat([ground.UNDER_M[1], ground.CLEAR_M], [len(laid_on), len(own_on)]), holes)
        _eased(grid, z, [m for m in own if m.name in mine], ends, laid_on)
    firm: dict[bool, list] = {True: [], False: [m for m in scene.meshes if m.name.startswith("RAILWAY")]}
    for m in over:
        if m.material not in SOFT:
            firm[_first(GROUND_MODELS, m.material, "") not in ("GRAVEL", "DIRT", "SAND")].append(m)
    paved, loose = _corners(firm[True]), _corners(firm[False])

    # What it's covered in: our ground's classes, and past them the far ground's.
    like = {far_ground.OPEN: far.materials[far_ground.OPEN].texture if far_ground.OPEN in far.materials else "",
            far_ground.TREES: "ground_canopy", far_ground.WATER: "ground_wet"}
    by_texture = {m.texture: m.name for m in scene.materials.values() if m.name in grass.BY_MATERIAL}
    wide = [(m, m.material) for m in own] + [
        (m, YARDS if m.material == far_ground.TOWN else by_texture.get(like.get(m.material, ""), "terrain")) for m in far.meshes if m.name.startswith(FAR)]
    names = sorted({name for _, name in wide})
    # The track's own ground wins over the far ground where they meet: rasterised last.
    layers = np.full((grid.size, grid.size), 255, np.uint8)
    for some in ([w for w in wide if w[0].name.startswith(FAR)], [w for w in wide if w[0].name.startswith(OWN)]):
        if some:
            tri = _corners(m for m, _ in some)
            value = np.concatenate([np.full(len(m.triangles), names.index(name), np.uint8) for m, name in some if len(m.triangles)])
            _, got = ground.rasterise(grid, tri, value)
            layers = np.where(got != 255, got, layers)
    if (layers == 255).any():  # beside the road and between the two grounds: whatever's nearest
        near = ndimage.distance_transform_edt(layers == 255, return_distances=False, return_indices=True)
        layers = layers[tuple(near)]
    beside = layers.copy()
    names += [*FEELS]
    _snow_on(level.look, grid, z, layers, names)

    def under(tri: np.ndarray) -> np.ndarray:
        if grid.cell > 1:
            return ground.squares(grid, tri)
        # Every square with its middle under it, and the ones beside those as far as something's laid there.
        return (ground.middles(grid, tri) < 255) | ndimage.binary_dilation(np.isfinite(ground.rasterise(grid, tri)[0]), np.ones((3, 3), bool)) & np.isfinite(laid)
    surface = ponds if sea is None else np.fmax(ponds, sea)
    layers[ground.mostly(np.nan_to_num(surface, nan=-np.inf) > z + WET_M)] = names.index(UNDER_WATER)
    layers[under(loose)] = names.index(UNDER_LOOSE)
    layers[under(paved)] = names.index(UNDER)
    layers[holes] = formats.HOLE

    stored, low, span = ground.stored(z)
    called = [_layer(level, n) for n in names]
    _put_terrain(level, stored, layers, called)
    _terrain_materials(level, scene, names)
    block = {"class": "TerrainBlock", "name": "theTerrain", "position": formats.rounded([grid.x0, grid.y0, low]),
             "terrainFile": level.path(TERRAIN), "materialTextureSet": f"{level.name}_texture_set", "squareSize": grid.cell,
             "maxHeight": span, "screenError": 16, "castShadows": True}
    # What the game has after rounding, for everything that stands on it.
    z = stored.astype(np.float32) * (span / formats.HEIGHT_STEPS) + low
    return Land(grid, block, z, names, beside, z if grid.cell == 1 else top, mine, ends, covered, ponds, sea, frozenset(of_sea), lakes)


def _lift(m: Mesh, up: np.ndarray) -> None:
    """Each corner of the mesh `up` by so much."""
    if up.any():
        m.positions = m.positions + np.column_stack([np.zeros(len(up)), up, np.zeros(len(up))]).astype(m.positions.dtype)


def _eased(grid: ground.Grid, z: np.ndarray, own: Sequence[Mesh], ends: np.ndarray, laid: np.ndarray) -> None:
    """The track's `own` ground comes down to the terrain towards where it `ends` (`ground.corners`): the terrain has to be lowered
    under it, by 20 or 30 cm at a bank, and its last corner stood that far over it, a step across a side road. No faster than `EASED`
    from anything `laid`, which it meets."""
    if not len(ends) or not len(laid):
        return
    last, beside = cKDTree(np.column_stack([ends.real, ends.imag])), beds.Laid(laid)
    most = float(np.max(ground.UNDER_M)) / EASED
    for m in own:
        at = from_ac(m.positions)
        off = last.query(at[:, :2], distance_upper_bound=most, workers=cpus.count())[0]
        some = np.flatnonzero((off > 0.01) & (off < most) & grid.inside(at))  # the last ones themselves go down under it
        up = np.zeros(len(at))
        over = at[some, 2] - grid.height(z, at[some]) - EASED * off[some]
        clear = np.maximum(beside.nearest(at[some, :2], most)[0] - TOUCHES_M, 0)
        up[some] = -np.clip(over, 0, EASED * clear)
        _lift(m, up)


def _feet_with(grid: ground.Grid, z: np.ndarray, up: np.ndarray, scenes: Iterable[Scene]) -> None:
    """The feet of whatever stands on the ground of heights `z` go `up` with it."""
    for m in (m for s in scenes for m in s.meshes if len(m.positions) and not _laid(m) and not _own(m) and not m.name.startswith((*WIDE, "WATER", "RAILWAY"))):
        at = from_ac(m.positions)
        _lift(m, np.where(np.abs(at[:, 2] - grid.height(z, at)) < STANDS_M, grid.height(up, at), 0) * grid.inside(at))


def _levelled(grid: ground.Grid, z: np.ndarray, side: beds.Beds, still: np.ndarray, scenes: list[Scene], own: Sequence[Mesh] = (),
              laid: np.ndarray | None = None) -> np.ndarray:
    """The heights with a level bed under each side road, but at the posts that stay as they are (`still`). What stands beside one
    in the `scenes`, such as a fence or a power pole, goes down with the ground it stood on. The track's `own` ground over the
    terrain is levelled as that is, but where it meets something `laid`."""
    apart = ndimage.distance_transform_edt(~still, sampling=grid.cell).astype(np.float32) if still.any() else np.full(z.shape, FAR_OFF_M, np.float32)
    reach = float(side.half.max(initial=0)) + grid.cell + beds.REACH_M
    near = np.zeros(z.shape, bool)
    at = np.round((side.xy - (grid.x0, grid.y0)) / grid.cell).astype(int)
    at = at[((at >= 0) & (at < grid.size)).all(axis=1)]
    near[at[:, 1], at[:, 0]] = True
    about = ndimage.distance_transform_edt(~near, sampling=grid.cell) < reach + grid.cell if near.any() else near
    out = z.copy()
    beside = None
    if laid is not None and len(laid):  # as much of it as the side roads come near
        i, j = (np.round((laid[..., a] - o) / grid.cell).astype(int).clip(0, grid.size - 1) for a, o in ((1, grid.y0), (0, grid.x0)))
        beside = beds.Laid(laid[about[i, j].any(axis=1)])
    side.standing(lambda xy: grid.height(z, xy), lambda xy: grid.height(apart, xy), beside)
    posts = np.flatnonzero(about)
    for some in (posts[k:k + POSTS_AT_ONCE] for k in range(0, len(posts), POSTS_AT_ONCE)):  # a city's are most of 16 million
        row, column = np.divmod(some, grid.size)
        points = np.column_stack([grid.x0 + column * grid.cell, grid.y0 + row * grid.cell, z[row, column]])
        out[row, column] = side.levelled(points, apart[row, column], grid.cell)
    _feet_with(grid, z, np.minimum(out - z, 0), scenes)
    for m in own if beside is not None else ():
        at = from_ac(m.positions)
        clear = np.maximum(beside.nearest(at[:, :2], beds.FREE_M)[0] - TOUCHES_M, 0)
        up = side.levelled(at, np.where(grid.inside(at), np.minimum(clear, grid.height(apart, at)), 0), grid.cell) - at[:, 2]
        _lift(m, up)
    return out


def _put_terrain(level: Level, stored: np.ndarray, layers: np.ndarray, called: list[str]) -> None:
    level.put(TERRAIN, formats.ter(stored, layers, called))
    level.put("theTerrain.terrain.json", formats.as_json(formats.ter_json(level.name, TERRAIN, len(stored), called), indent=1))


def _snow_on(at: seasons.Look, grid: ground.Grid, z: np.ndarray, layers: np.ndarray, names: list[str]) -> None:
    """The snow on the terrain: each of `layers` (an index into `names` for every post) as one of its own under each state of
    the snow, `terrain_snow2` say, put after the rest of the `names`."""
    if not at.snow:
        return
    plain = len(names)
    for a in range(0, grid.size, 256):  # in strips: a long road's whole terrain at once is over a gigabyte
        rows = slice(a, min(a + 256, grid.size))
        more = slice(max(a - 1, 0), min(rows.stop + 1, grid.size))
        up, along = np.gradient(z[more], grid.cell)
        steep = np.hypot(up, along)[a - more.start:][:rows.stop - a]
        x, y = grid.points(rows)
        state, these = seasons.states(at, x[0], y[:, 0], z[rows], steep), layers[rows]
        was = these.copy()
        for k, s in np.unique(np.stack([was[state > 0], state[state > 0]]), axis=1).T:
            if k < plain and seasons.shows(_source(names[k])[0], s):
                called = f"{names[k]}{_snowy(s)}"
                if called not in names:
                    names.append(called)
                these[(was == k) & (state == s)] = names.index(called)


TERRAIN_PX = 1024
# The ground as it's seen from above, against its materials' pictures, which are dark for the game: how much lighter, up to how
# light, and how much greyer.
GROUND_LIGHT, BRIGHT, HAZE = 1.35, 160, 0.2
NAVIGATION = "art/navigation.png"  # the picture of the whole terrain that the game's navigation has under its roads


def _layer(level: Level, name: str) -> str:
    """A ground material's name in the level: never one a mesh's material has too, as our verge's and our ground's are."""
    return f"{level.name}_ground_{name.removeprefix('terrain_')}"


def _source(layer: str) -> tuple[str, int]:
    """Which of our ground's materials a layer of the terrain looks like, and the state of the snow on it."""
    layer = layer.replace(MOWN, "")
    plain = snow.base(layer)
    looks = "terrain_bare" if plain == UNDER_WATER else "terrain" if plain in FEELS else plain
    return looks, int(layer.rpartition(snow.SUFFIX)[2]) if plain != layer else snow.BARE


def _feels(layer: str) -> str:
    """The game's ground model for a layer of the terrain."""
    return FEELS.get(layer) or _ground_model(*_source(layer), "GRASS")


def _moved(level: Level, land: Land, row: np.ndarray, column: np.ndarray, z: np.ndarray) -> None:
    """These posts of the terrain at the height `z`, in the level's file too."""
    made = (level.root / TERRAIN).read_bytes()
    stored, layers, called = formats.read_ter(turn_over.turned(TERRAIN, made) if level.mirrored else made)
    step, low = land.block["maxHeight"] / formats.HEIGHT_STEPS, land.block["position"][2]
    stored = stored.copy()
    stored[row, column] = np.clip((z - low) // step, 0, formats.HEIGHT_STEPS - 1).astype(stored.dtype)
    _put_terrain(level, stored, layers, called)
    land.z[row, column] = stored[row, column] * step + low


def _raised(level: Level, land: Land, higher: np.ndarray, scenes: Iterable[Scene]) -> None:
    """The terrain up by as much as it's to be `higher` at each post, or down where that's under nothing. What stands on it in the
    `scenes` goes down with it."""
    row, column = np.nonzero(np.abs(higher) > 1e-3)
    if len(row):
        _feet_with(land.grid, land.z, np.minimum(higher, 0), scenes)
        _moved(level, land, row, column, land.z[row, column] + higher[row, column])


def _filled_at_ends(level: Level, land: Land, decks: Iterable[side_bridges.Bridge], ways: Sequence[side_bridges.Way]) -> int:
    """The terrain level across the ends of the `decks`, as the road there: how many of its posts had to go up. A bank's edge isn't square
    to the road, so at one side of a bridge's end there was a hole up to 0.6 m deep between it and the ground. Not on another of the
    `ways`, which goes by further down."""
    grid, up = land.grid, land.z.copy()
    lines = [shapely.LineString(w.line) for w in ways]
    tree = shapely.STRtree(lines)
    for b in decks:
        for end, by in ((0, 1), (-1, -2)):
            out = (b.line[end] - b.line[by]) / max(np.hypot(*(b.line[end] - b.line[by])), 1e-9)
            half = b.width / 2 + side_bridges.BESIDE_M
            (left, low), (right, high) = (np.round((b.line[end] - (grid.x0, grid.y0) + s * (half + AT_ENDS_M)) / grid.cell).astype(int).clip(0, grid.size - 1) for s in (-1, 1))
            row, column = (a.ravel() for a in np.mgrid[low:high + 1, left:right + 1])
            from_end = np.column_stack([column, row]) * grid.cell + (grid.x0, grid.y0) - b.line[end]
            on, off = from_end @ out, np.abs(from_end @ (-out[1], out[0]))
            # As flat across as the deck at its end, and from there on as much lower at its sides as the ground under a road may be.
            level_with = np.where(on > 0, grid.height(land.z, b.line[end] + np.maximum(on, 0)[:, None] * out), b.top[end])
            level_with = level_with - beds.CAMBER * off * np.clip(on / AT_ENDS_M, 0, 1)
            here = (-FILLED_M <= on) & (on <= AT_ENDS_M) & (off <= half) & (level_with - land.z[row, column] < FILLED_M)
            row, column, level_with = row[here], column[here], level_with[here]
            place = shapely.Point(b.line[end])
            others = [w for w in tree.query(place, "dwithin", half + AT_ENDS_M + BESIDE_ENDS_M)
                      if w not in b.ways and w not in b.onto and lines[w].distance(place) > beds.JOINED_M]
            posts = shapely.points(np.column_stack([column, row]) * grid.cell + (grid.x0, grid.y0))
            off_them = np.all([shapely.distance(lines[w], posts) > ways[w].width / 2 + grid.cell for w in others] or [np.ones(len(row), bool)], axis=0)
            row, column = row[off_them], column[off_them]
            up[row, column] = np.maximum(up[row, column], level_with[off_them])
    row, column = np.nonzero(up > land.z + 0.01)
    if len(row):
        _moved(level, land, row, column, up[row, column])
        land.top[row, column] = np.maximum(land.top[row, column], land.z[row, column])
    return len(row)


def _dug_out(level: Level, land: Land, meshes: Iterable[Mesh], where: shapely.Geometry | None = None, ends: shapely.Geometry | None = None) -> int:
    """The terrain out of the way of the `meshes` of side road that lie on it or in it, `where` they do: how many of its posts had
    to go down. Not one that's as much higher as a bridge would be. By their `ends`, where a car comes on to them, it goes down less."""
    grid = land.grid
    over = ground.rasterise(grid, _corners(meshes))[0]
    with np.errstate(invalid="ignore"):
        row, column = np.nonzero((land.z > over - UNDER_ROAD_M) & (land.z < over + beds.DECK_M))
    x, y = grid.x0 + column * grid.cell, grid.y0 + row * grid.cell
    if where is not None:
        inside = shapely.contains_xy(where, x, y)
        row, column, x, y = row[inside], column[inside], x[inside], y[inside]
    deep = np.full(len(row), UNDER_ROAD_M)
    if ends is not None and len(row):
        deep *= np.clip(shapely.distance(ends, shapely.points(x, y)) / side_bridges.UP_OVER_M, AT_END, 1)
    lower = land.z[row, column] > over[row, column] - deep
    row, column, deep = row[lower], column[lower], deep[lower]
    if len(row):
        _moved(level, land, row, column, over[row, column] - deep)
        land.top[row, column] = np.minimum(land.top[row, column], land.z[row, column])
    return len(row)


def _over_openings(roads: list[dict], opened: Scene, where: shapely.Geometry, up: Callable[[np.ndarray], np.ndarray]) -> list[dict]:
    """The side `roads` as high as the `opened` strips of them, and beside those as much further `up` as the ground there."""
    top, out = validate._Cover(_corners(opened.meshes)[:, :, [0, 2, 1]]).top, []
    for o in roads:
        if o["name"].startswith("road_") and _on_ground(o) and where.intersects(shapely.LineString((nodes := np.array(o["nodes"], float))[:, :2])):
            on = top(nodes[:, :2])
            on[~shapely.contains_xy(where, *nodes[:, :2].T)] = np.nan
            nodes[:, 2] = np.where(np.isfinite(on), on, nodes[:, 2] + up(nodes[:, :2]))
            o = o | {"position": formats.rounded(nodes[0, :3]), "nodes": [formats.rounded(n) for n in nodes]}
        out.append(o)
    return out


def _under_side_roads(level: Level, land: Land, roads: list[dict], look: grass.Look) -> np.ndarray:
    """Sealed or gravel ground under each side road, so that a car feels one there and no grass comes up through it: in the
    terrain's squares with their middle in it, where they aren't paved already. Any other square that it touches is `MOWN`, where
    grass grows in this `look`. Returns what every square is, as an index into the land's `names`."""
    made = (level.root / TERRAIN).read_bytes()
    stored, layers, called = formats.read_ter(turn_over.turned(TERRAIN, made) if level.mirrored else made)
    names, grid = land.names, land.grid
    soft = np.array([_feels(n) in SOFT_MODELS for n in names] + [False] * (256 - len(names)))
    strips, under = [np.zeros((0, 3, 3))], []
    for road in roads:
        if road["name"].startswith("road_") and _on_ground(road):
            nodes, sealed = np.array(road["nodes"]), not road["material"].endswith("gravel")
            strips.append(ground.strip(nodes[:, :2], max(float(nodes[0, 3]), grid.cell) / 2, float(sealed)))  # asphalt goes over gravel
            under += [names.index(UNDER_SEAL if sealed else UNDER_GRAVEL)] * len(strips[-1])
    found = ground.middles(grid, np.concatenate(strips), np.array(under, np.uint8))
    beside, now = ground.squares(grid, np.concatenate(strips)) & (found == 255), layers.copy()
    made = {m.get("internalName"): m for m in level.materials.get("art/terrains", {}).values()}
    for k in np.unique(layers[beside & (layers < len(names))]):
        if _tufts(look, names[k]):
            if (bare := names[k] + MOWN) not in names:  # a town's yards are that already
                names.append(bare)
                called.append(called[k] + MOWN)
                level.material("art/terrains", formats.terrain_material_as(made[called[k]], called[-1]))
            now[beside & (layers == k)] = names.index(bare)
    now = np.where((found < 255) & soft[layers], found, now).astype(np.uint8)
    _put_terrain(level, stored, now, called)
    return now


def _terrain_materials(level: Level, scene: Scene, names: list[str]) -> None:
    folder, px = "art/terrains", TERRAIN_PX

    def noise(seed: int, beta: float) -> np.ndarray:  # its mean 0, its spread 1
        n = textures.tileable_noise(px, beta, seed)
        return (n - n.mean()) / n.std()

    def grey(seed: int, beta: float, spread: float) -> Image.Image:
        return Image.fromarray(np.clip(128 + spread * noise(seed, beta), 0, 255).astype(np.uint8))

    def slopes(seed: int, beta: float, strength: float) -> Image.Image:
        h = noise(seed, beta) * strength
        dx, dy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
        n = np.stack([-dx, dy, np.ones_like(h)], axis=-1)  # green up the picture, as the game has it
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        return Image.fromarray(np.round((n * 0.5 + 0.5) * 255).astype(np.uint8))

    shared = {"grey_macro": level.ground_picture("grey_macro", grey(301, 2.0, 22)),
              "grey_detail": level.ground_picture("grey_detail", grey(302, 1.0, 26)),
              "normal": level.ground_picture("flat", Image.new("RGB", (px, px), (128, 128, 255)), "normal"),
              "normal_macro": level.ground_picture("macro", slopes(303, 2.2, 1.5), "normal"),
              "normal_detail": level.ground_picture("detail", slopes(304, 1.4, 0.5), "normal"),
              "rough": level.ground_picture("rough", Image.new("L", (px, px), 235), "data"),
              "white": level.ground_picture("white", Image.new("L", (px, px), 255), "data"),
              "half": level.ground_picture("half", Image.new("L", (px, px), 128), "data")}
    for name in names:
        source, state = _source(name)
        ground_class = grass.BY_MATERIAL[source]
        texture = scene.materials[source].texture if source in scene.materials else ground_class.texture
        im = _picture_of(scene, texture).convert("RGB")
        if state:
            im = seasons.snowed(im, source, state)
        level.material(folder, formats.terrain_material(
            _layer(level, name), _feels(name),
            shared | {"colour": level.ground_picture(f"{texture}{_snowy(state)}", im.resize((px, px), Image.Resampling.LANCZOS))},
            ground_class.tile_m))
    level.material(folder, {"name": f"{level.name}_texture_set", "class": "TerrainMaterialTextureSet",
                            "persistentId": persistent_id("texture set", level.name), "baseTexSize": [px, px],
                            "macroTexSize": [px, px], "detailTexSize": [px, px]})


# -- trees and grass -------------------------------------------------------------------

def _trees_of(r: OneRoad, land: Land, side_roads: list[dict], lighter: bool) -> tuple[list[str], dict[str, np.ndarray]] | None:
    """The kinds of a road's trees, and each tree's kind, place, angle and size, stood on the ground this level has. None on
    the `side_roads`."""
    placement = r.work.root / scenery_stage.STAGE / "treefx" / "placement.npz"
    if not placement.exists():
        return None
    p = dict(np.load(placement))
    keep = np.ones(len(p["model"]), bool)
    if r.no_trees:
        gone = cKDTree(r.no_trees)
        keep = gone.query(p["pos"][:, [0, 2]])[0] > track_stage.DROPPED_TREE_M
    pos = np.array(p["pos"], float)
    if r.tree_ground is not None:
        stand = r.tree_ground(pos[:, [0, 2]])
        pos[:, 1] = np.where(np.isfinite(stand), stand, pos[:, 1])
    pos, grid = from_ac(pos), land.grid
    pos[:, 2] += r.moved(pos)
    keep &= ~shapely.contains_xy(_side_roads(side_roads, TREES_OFF_M), pos[:, 0], pos[:, 1])  # an ordinary track has only their start
    on_terrain = grid.inside(pos)  # and not on the track's own ground laid over it
    at = np.floor((pos[on_terrain, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int)
    on_terrain[on_terrain] = ~land.covered[at[:, 1], at[:, 0]]
    pos[on_terrain, 2] = grid.height(land.z, pos[on_terrain])
    names = [str(n) for n in p["names"]]
    if lighter:
        those = np.flatnonzero(keep)
        keep[those[~track_stage._lighter_trees(r.work, r.scene.frame, {k: p[k][those] for k in ("pos", "model", "size")},
                                               np.array([treefx.model(n).box[0] for n in names]))]] = False
    keep &= r.holds(pos)
    return names, {"kind": np.array(names)[p["model"]][keep], "pos": pos[keep], "angle": p["angle"][keep], "size": p["size"][keep]}


def _far_trees(roads: list[OneRoad], land: Land, side_roads: list[dict], known: dict, strip, houses) -> dict[str, np.ndarray]:
    """Trees along the side roads past the track's own (`core.beamng.roadside`), stood on the ground: like those `known`, and off the
    water, the `side_roads` and the `houses` there."""
    near = [r for r in side_roads if r["name"].startswith("road_") and shapely.dwithin(strip, shapely.LineString(np.array(r["nodes"])[:, :2]), 100.0)]
    off = shapely.union_all([_side_roads(near, TREES_OFF_M), *shapely.buffer(np.array([b.poly for b in houses], dtype=object), 3.0)])
    made = roadside.trees(strip, [shapely.LineString(r.route.xy) for r in roads], off, land.grid, land.beside, land.names, known, np.random.default_rng(0))
    pos, grid = made["pos"], land.grid
    pos[:, 2] = grid.height(land.z, pos)
    at = np.round((pos[:, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int).clip(0, grid.size - 1)
    dry = ~np.isfinite(land.water[at[:, 1], at[:, 0]]) & (pos[:, 2] > (-np.inf if land.sea is None else land.sea))
    return {k: v[dry] for k, v in made.items()}


def _forest(level: Level, roads: list[OneRoad], land: Land, side_roads: list[dict], lighter: bool = False, strip=None, houses=()) -> tuple[dict[str, int], np.ndarray]:
    """The trees, less those a road's own track leaves out (`OneRoad.no_trees`) and those on the `side_roads`, and with `lighter` less those that its lighter
    trees do. More go along a `strip` of side roads further out, off the `houses` there. Returns how many of each kind, and each one's
    x, y and size."""
    found = [t for r in roads if (t := _trees_of(r, land, side_roads, lighter)) is not None]
    for r in roads:
        r.tree_ground = None  # it's a quarter of a gigabyte on a long road, and what follows takes the most of all
    memory.give_back()
    if not found:
        return {}, np.zeros((0, 3))
    p = {k: np.concatenate([t[k] for _, t in found]) for k in found[0][1]}
    if strip is not None:
        far = _far_trees(roads, land, side_roads, p, strip, houses)
        log.info("trees along the side roads further out: %d", len(far["kind"]))
        p = {k: np.concatenate([v, far[k]]) for k, v in p.items()}
    pos = p["pos"]
    definitions, count, pictures = {}, {}, {}
    for kind in dict.fromkeys(n for names, _ in found for n in names):
        mine = np.flatnonzero(p["kind"] == kind)
        if not len(mine):
            continue
        model, has, folder = treefx.model(kind), level.look.leaves(kind, pos[mine]), "art/shapes/trees"
        for leaves in np.unique(has):
            own, look, these = {}, {}, mine[has == leaves]
            for m in sorted({m for lod in model.lods for m in lod}):
                cut = m in plants.CUT_OUT
                called = f"{m}_{leaves}" if cut and leaves else m
                own[m] = f"{level.name}_{called}"
                if called in pictures:
                    look[m] = pictures[called]
                    continue
                im = seasons.leaves(m, plants.PICTURES[m](), leaves) if called != m else plants.PICTURES[m]()
                look[m] = pictures[called] = im
                colour, opacity = level.cut_out(called, im, folder) if cut else (level.picture(called, im, folder), "")
                level.material(folder, formats.material(
                    own[m], colour, opacity=opacity, alpha_ref=127 if cut else 0, both_sides=cut,
                    roughness=0.85, ground="" if cut else "WOOD", leaf=cut))
            shape = f"{folder}/{kind}{leaves and '_' + leaves}.dae"
            name = f"{level.name}_{Path(shape).stem}"
            level.put(shape, plants.shape(model, own))
            for ending, picture in plants.far_pictures(model, look).items():
                level.put(shape + ending, picture)
            definitions[name] = plants.definition(name, level.path(shape), model) | {"persistentId": persistent_id("tree", name)}
            level.put(f"forest/{name}.forest4.json", formats.lines(
                {"type": name, "pos": formats.rounded(pos[i]), "rotationMatrix": formats.turned(p["angle"][i]),
                 "scale": round(float(p["size"][i]), 3)} for i in these))
        count[kind] = len(mine)
    level.put("art/forest/managedItemData.json", formats.as_json(definitions, indent=1))
    return count, np.column_stack([pos[:, :2], p["size"]])


def grass_atlas(look: grass.Look) -> str:
    """Whose grass pieces a look grows: a summer look draws a green one's (`grassfx.LAYOUTS`)."""
    return look.plants or look.key


def _tufts(look: grass.Look, layer: str) -> grass.GroundClass | None:
    """The class of a layer of the terrain that grass grows on, or None."""
    ground_class = grass.BY_MATERIAL.get(snow.base(layer))
    bare = layer.endswith(_snowy(snow.FULL)) or MOWN in layer or ground_class is None or look.config(ground_class)[0] is None
    return None if bare else ground_class


def _grass(level: Level, scene: Scene, look: grass.Look, names: list[str]) -> list[dict]:
    out = []
    atlas = grassfx.atlas(look=grass_atlas(look))
    folder = "art/shapes/groundcover"
    for layer in names:
        name, ground_class = snow.base(layer), _tufts(look, layer)
        if ground_class is None:
            continue
        texture = scene.materials[name].texture if name in scene.materials else ground_class.texture
        im = plants.tinted(atlas, textures.mean_colour(_picture_of(scene, texture).convert("RGB")))
        colour, opacity = level.cut_out(f"grass_{name}", im, folder, opacity="grass_o")
        material = level.material(folder, formats.material(
            f"{level.name}_grass_{name}", colour, opacity=opacity, alpha_ref=100, both_sides=True, roughness=0.95,
            leaf=True))
        out.append(plants.cover(f"cover_{layer}", _layer(level, layer), material, ground_class, look))
    return out


# -- roads the game's own traffic knows ----------------------------------------------------

def _nodes(line: shapely.LineString, every: float = NODE_EVERY_M) -> np.ndarray:
    """Points along a line: its own corners, and between them no gap over `every`."""
    return np.asarray(shapely.segmentize(line, every).coords)[:, :2]


def _decal_road(level: Level, name: str, xy: np.ndarray, z: np.ndarray, width: float, material: str, drivability: float, *,
                lanes: tuple[int, int] = (1, 1), limit: float = 0, over_objects: bool = False, priority: int = SEAL_OVER,
                looped: bool = False, subdivided: bool = False) -> dict:
    """One road the game's traffic knows. `width` is one for all of it or one a point, `lanes` how many there are its own way
    and the other (none: it's one way), and `limit` its speed limit in km/h, 0 for the game to make one up. Where cars keep left,
    as in every country we have, the lanes on the left go the road's own way, also on a one-way street. `subdivided`: the game's
    cars go by the curve the game draws through the points, whose width it measures on the ground, and not by the points and
    `width`. That's for a road with a flat one of its own under it: where the ground is a metre higher on both sides, it finds
    no edge, takes the road to be endless, and loses every other road on its map in it."""
    nodes = np.column_stack([xy, z, np.broadcast_to(width, len(xy))])
    return {"class": "DecalRoad", "name": name, "position": formats.rounded(nodes[0, :3]), "material": material,
            "nodes": [formats.rounded(n) for n in nodes], "textureLength": 12, "breakAngle": 3, "renderPriority": priority,
            "improvedSpline": True, "smoothness": 0.5, "overObjects": over_objects, "useSubdivisions": subdivided, "drivability": drivability,
            "autoLanes": False, "lanesLeft": lanes[0], "lanesRight": lanes[1], "oneWay": not lanes[1],
            "speedLimit": f"{limit / 3.6:.2f}",  # as text: the game passes over a number
            "startEndFade": [0, 0], "distanceFade": [0, 0], "looped": looped}


def _spaced(road: dict) -> dict:
    """A road without the points in it that are all but on top of the one before: the game has no direction between two such, and
    said that something of the road was infinitely far off. Its ends stay."""
    nodes, keep = np.array(road["nodes"]), [0]
    for k in range(1, len(nodes) - 1):
        if min(np.hypot(*(nodes[k] - nodes[j])[:2]) for j in (keep[-1], -1)) >= NODES_APART_M:
            keep.append(k)
    return road if len(keep) + 1 >= len(nodes) else road | {"nodes": [road["nodes"][k] for k in (*keep, len(nodes) - 1)]}


def _one_over_another(roads: list[dict]) -> list[dict]:
    """The same roads, with no point of one that the game would make one with a point of another over it (`core.beamng.road_map`)."""
    open_ = [i for i, o in enumerate(roads) if o["drivability"] > 0 and not o["useSubdivisions"]]
    if not open_:
        return roads
    was = [np.array(roads[i]["nodes"], float) for i in open_]
    out, moved = list(roads), 0
    for i, old, new in zip(open_, was, road_map.over_each_other(was)):
        if not np.array_equal(old, new):
            out[i], moved = roads[i] | {"nodes": [formats.rounded(n) for n in new]}, moved + 1
    if moved:
        log.info("roads with a point too near another's over or under them: %d", moved)
    return out


def _in_pieces(road: dict, cell: float) -> list[dict]:
    """A road that's drawn on the ground, in pieces from point to point that are small enough for the game to draw all of each
    (`DRAWN_M2`), cut where it's straightest."""
    nodes = np.array(road["nodes"])
    if road["material"].endswith("_unseen") or road["looped"] or len(nodes) < 3:
        return [road]
    step = np.diff(nodes[:, :2], axis=0)
    size = np.hypot(*step.T)
    area = np.concatenate([[0.0], np.cumsum(size * (nodes[:-1, 3] + nodes[1:, 3]) / 2)])
    most = DRAWN_M2[0] if cell < 2 else DRAWN_M2[1]
    way = step / np.maximum(size, 1e-6)[:, None]
    bend = np.concatenate([[0.0], 1 - np.einsum("ij,ij->i", way[:-1], way[1:]), [0.0]])
    cuts = [0]
    while area[-1] - area[cuts[-1]] > most:
        reached = area - area[cuts[-1]]
        may = np.flatnonzero((reached > most / 2) & (reached <= most) & (np.arange(len(nodes)) < len(nodes) - 1))
        cuts.append(int(may[bend[may].argmin()]) if len(may) else max(cuts[-1] + 1, int(np.searchsorted(reached, most)) - 1))
        if cuts[-1] >= len(nodes) - 1:
            cuts.pop()
            break
    return [road | {"name": road["name"] + (f"_{k}" if k else ""), "position": road["nodes"][a][:3], "nodes": road["nodes"][a:b + 1]}
            for k, (a, b) in enumerate(zip(cuts, [*cuts[1:], len(nodes) - 1]))]


def _shared_out(level: Level, pieces: list[dict], cell: float) -> list[dict]:
    """The same pieces of road, with no more of one material than the game draws of it in a level (`OF_ONE_M2`): from there on
    they have the next copy of it, under a name of its own."""
    most = OF_ONE_M2[0] if cell < 2 else OF_ONE_M2[1]
    laid: dict[str, float] = {}
    out = []
    for o in pieces:
        name = o["material"]
        if not name.endswith("_unseen"):
            nodes = np.array(o["nodes"])
            area = float((np.hypot(*np.diff(nodes[:, :2], axis=0).T) * (nodes[:-1, 3] + nodes[1:, 3]) / 2).sum())
            before = laid.get(name, 0.0)
            laid[name] = before + area
            if copy := int((before + area) // most):
                made = level.materials["art/road"][name]
                name = f"{name}_{copy + 1}"
                if name not in level.materials["art/road"]:
                    level.material("art/road", made | {"name": name, "mapTo": name, "persistentId": formats.persistent_id("material", name)})
        out.append(o | {"material": name})
    return out


def _over_a_mesh(land: Land, nodes: np.ndarray, width: float) -> bool:
    """Whether a side road runs over any of the track's own ground that lies over the terrain."""
    if not land.over:
        return False
    line = shapely.segmentize(shapely.LineString(nodes), land.grid.cell / 2)
    xy = np.concatenate([shapely.get_coordinates(line if not off else shapely.offset_curve(line, off)) for off in (0, -width / 2, width / 2)])
    at = np.floor((xy - (land.grid.x0, land.grid.y0)) / land.grid.cell).astype(int).clip(0, land.grid.size - 1)
    return bool(land.covered[at[:, 1], at[:, 0]].any())


def _over_a_deck(decks_: Iterable[side_bridges.Bridge], nodes: np.ndarray, ground: np.ndarray) -> bool:
    """Whether the end of a side road on the ground has a bridge's deck over it, which goes on that far past the bridge's own end. The game
    puts its cars down as high as it takes the road to be: on the `ground` under its points, inside the deck, without `overObjects`."""
    return any((np.nan_to_num(b.height(nodes) - ground) > ON_DECK_M).any() for b in decks_)


def _limit(tags: dict, mph: bool) -> float:
    """A side road's speed limit in km/h: what's mapped, or a town street's usual one."""
    town = TOWN_MPH * usual_roads.MILE_KM if mph else TOWN_KMH
    return usual_roads.limit_kmh(tags) or (town if tags.get("highway") == "residential" else 0.0)


def _lanes(tags: dict, width: float, along: bool = True) -> tuple[int, int]:
    """How many lanes go `along` a mapped road and the other way, and no more than it's drawn wide enough for."""
    fit = max(int(width / LEAST_LANE_M), 1)
    ahead, other = (signals.lanes_in(tags, way) or 1 for way in (along, not along))
    return (min(ahead, fit), 0) if signals.is_one_way(tags) else (ahead, other) if ahead + other <= fit else (1, 1)


def _side_road(tags: dict) -> tuple[float, bool, tuple[int, int]]:
    """How wide a side road is, as an ordinary track has its first few metres, whether it's gravel or dirt, and its lanes."""
    gravel = section.loose(section.surface_class(tags))
    width = round(section.width_from_tags(tags, unsealed=gravel)[0], 1)
    ahead, other = _lanes(tags, width)
    return width, gravel, (min(ahead, MOST_LANES), other)


def _route_roads(level: Level, work: WorkDir, c, sec, frame, joins: list[float], material: str, name: str = "route") -> list[dict]:
    """The route as the game's traffic knows it: a road for each stretch with the same lanes and speed limit, as wide as it's
    drawn, with a point wherever another road meets it (`joins`, m along it). The first is called `name`."""
    s, closed = c["s"], race_track.is_closed(c["xy"])
    d = np.column_stack([np.cos(c["heading"]), np.sin(c["heading"])])
    # The game shares a road's width out among its lanes, so its points are in the middle of all of them.
    # A motorway's hard shoulder isn't one of them (`core.motorways`).
    left = sec["half_left"] - (np.where(sec["own_edges"], sec["aside_left"], 0.0)
                               if "own_edges" in sec and "aside_left" in sec else 0.0)
    aside = (left - sec["half_right"]) / 2
    xy = c["xy"] - (frame.e0, frame.n0) + aside[:, None] * np.column_stack([-d[:, 1], d[:, 0]])
    width = left + sec["half_right"]
    lanes = [_lanes(r["tags"], np.median(width[c["run"] == k]) if (c["run"] == k).any() else 0, not r.get("reversed"))
             for k, r in enumerate(work.read_json("01_route", "runs.json"))]
    # A wide one-way street's traffic has its middle two or three lanes (`MOST_LANES`), each as wide as it's painted.
    left_out = [2 * max(math.ceil((a - MOST_LANES) / 2), 0) if not b else 0 for a, b in lanes]
    width = width * (1 - np.array([n / (a + b) for n, (a, b) in zip(left_out, lanes)])[c["run"]])
    lanes = [(a - n, b) for n, (a, b) in zip(left_out, lanes)]
    guide = work.root / mesh_stage.STAGE / "road_guide.json"
    limits = json.loads(guide.read_text(encoding="utf-8"))["limits"] if guide.exists() else []
    limit = np.zeros(len(s))
    for at, ahead, _ in limits:
        limit[s >= at] = ahead or 0
    kinds = np.unique(np.column_stack([np.array(lanes)[c["run"]], limit]), axis=0, return_inverse=True)[1].ravel()
    ends = [0, *(np.flatnonzero(np.diff(kinds)) + 1), len(s) - 1]
    must = sorted({int(np.abs(s - at).argmin()) for at in joins} | set(ends))
    regular = [i for i in range(0, len(s), 10) if np.abs(np.array(must) - i).min() >= 4]
    points = np.array(sorted({*must, *regular}))
    looped = closed and len(ends) == 2
    if looped:  # the last place is the first again
        points = points[:-1]
    out = []
    for k, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        i = points[(points >= a) & (points <= b)]
        if len(i) < 2:
            continue
        out.append(_decal_road(level, name if not out else f"{name}_{len(out) + 1}", xy[i], c["z"][i] - frame.h0,
                               np.round(width[i], 1), material, 1.0,
                               lanes=lanes[c["run"][a]], limit=limit[a], over_objects=True, priority=1, looped=looped, subdivided=True))
    return out


def _layout_roads(level: Level, route: Route, ways: list[beamng_track.Way], material: str) -> tuple[list[dict], list[float]]:
    """The stretches of road that a race track's other layouts have to themselves, as the game's cars know them, and where along
    the main lap (m) they leave it and join it. One that two layouts share is there once, and open both ways if they drive it so."""
    lap = shapely.LineString(route.xy).simplify(0.05)
    known, out, joins = [lap], [], []
    for way in (w for w in ways if w.road is not None):
        rows = way.road[:-1]  # a lap ends where it began
        apart = shapely.distance(shapely.MultiLineString(known), shapely.points(rows[:, :2])) > LAYOUT_APART_M
        if apart.all():
            continue
        first = int(np.flatnonzero(~apart)[0])  # from where it's on a road that's there already, so no stretch runs over the lap's end
        rows, apart = np.roll(rows, -first, axis=0), np.roll(apart, -first)
        edge = np.flatnonzero(np.diff(np.concatenate([apart, [False]]).astype(int)))
        for a, b in edge.reshape(-1, 2):
            part = rows[np.arange(a, b + 2) % len(rows)]  # with the last place on the road it leaves and the first on the one it joins
            if len(part) < LAYOUT_LEAST_M:
                continue
            xy = part[:, :2].copy()
            for end in (0, -1):  # it meets that road in its middle, as a side road does
                p = shapely.Point(xy[end])
                road = min(known, key=p.distance)
                xy[end] = shapely.get_coordinates(road.interpolate(road.project(p)))[0]
                joins += [lap.project(p) * route.s[-1] / lap.length] if road is lap else []
            i = np.unique(np.linspace(0, len(part) - 1, round(len(part) / 5) + 1).round().astype(int))  # near enough together for a chicane
            out.append(_decal_road(level, f"route_layout_{len(out) + 1}", xy[i], part[i, 2], np.round(part[i, 3] + part[i, 4], 1), material, 1.0,
                                   lanes=(1, 0), over_objects=True, priority=1, subdivided=True))
            known.append(shapely.LineString(xy))
    laps = [w.road[:-1, :2] for w in ways if w.road is not None]
    return [o | ({"lanesRight": 1, "oneWay": False} if any(_against(line, lap) for lap in laps) else {})
            for o, line in zip(out, known[1:], strict=True)], joins


def _named(work: WorkDir, c, sec, frame, title: str, sides: list[tuple[str, str, shapely.LineString, float]]) -> list[street_names.Street]:
    """The names of the streets, for the game's small map: the route's where it isn't what the level is called, and those of
    `sides` (name, kind, line, width), the nearest to it first."""
    s, xy = c["s"], c["xy"] - (frame.e0, frame.n0)
    guide = work.root / mesh_stage.STAGE / "road_guide.json"
    named = json.loads(guide.read_text(encoding="utf-8"))["roads"] if guide.exists() else []
    streets = []
    for (a, name, number), b in zip(named, [*(n[0] for n in named[1:]), s[-1] + 1]):
        part = (s >= a) & (s <= b)
        if (name := name or number) and name != title and part.sum() > 1:
            half = float(np.max((sec["half_left"] + sec["half_right"])[part])) / 2
            streets.append(street_names.Street(name, shapely.LineString(xy[part]), half + BESIDE_M, 10))
    route = shapely.LineString(xy).simplify(0.1)
    ranks = list(reversed(SIDE_ROADS))
    return streets + [street_names.Street(name, line, width / 2 + BESIDE_M, 1 + ranks.index(kind))
                      for name, kind, line, width in sorted(sides, key=lambda x: route.distance(x[2])) if name != title]


def _cut_where_met(line: shapely.LineString, met: np.ndarray, beside, clear) -> list[tuple[shapely.LineString, bool, bool]]:
    """A road's pieces outside `beside`, the strip along the route, and whether each end of them meets the route there: only where
    the map says that the two meet (`met`, m along the line). One that goes over or under the route is left whole where there's
    room (`clear`, of its part in the strip), and has a gap there where the height data has them both at one height."""
    gone = []
    for part in shapely.get_parts(shapely.intersection(line, beside)):
        if part.geom_type == "LineString":
            a, b = sorted(shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(part)[[0, -1]])))
            joined = bool(((met > a - MEETS_M) & (met < b + MEETS_M)).any())
            if joined or not clear(part):
                gone.append((a, b, joined))
    out, at, before = [], 0.0, bool((met < 0.1).any())
    for a, b, joined in [*sorted(gone), (line.length, line.length, bool((met > line.length - 0.1).any()))]:
        if a > at:
            out.append((shapely.ops.substring(line, at, a), before, joined))
        at, before = max(at, b), joined
    return out


def _meets_once(piece: shapely.LineString, meets: Sequence[bool], routes: Sequence[shapely.LineString]) -> list[bool]:
    """Whether each end of a piece `meets` one of the routes, with the further end of what's left of a street off it where a route starts
    or stops a few metres along: with both joined to the route's own end, the street was folded, and the game's map of the roads broke."""
    if all(meets) and piece.length < 2 * JOINS_M:
        ends = [shapely.Point(piece.coords[k]) for k in (0, -1)]
        off = [[route.distance(end) for route in routes] for end in ends]
        k, other = (int(np.argmin(each)) for each in off)
        if k == other and abs(routes[k].project(ends[0]) - routes[k].project(ends[1])) < JOINS_M / 2:
            return [off[0][k] < off[1][k], off[0][k] >= off[1][k]]
    return list(meets)


def _merges(route: shapely.LineString, at: shapely.Point, ahead: np.ndarray) -> float:
    """How far along a route a side road joins it that ends beside it, going `ahead`: straight on from there. Taken square across, a ramp
    that came in alongside turned by 80 degrees, and back again in the middle of the route."""
    on = route.project(at)
    if not 1 < on < route.length - 1:  # it goes on from where the route ends
        return on
    a, b = (shapely.get_coordinates(route.interpolate(on + d))[0] for d in (-1, 1))
    with_it, across = (b - a) @ ahead, abs((b - a)[0] * ahead[1] - (b - a)[1] * ahead[0])
    further = min(route.distance(at) * abs(with_it) / max(across, 1e-6), MERGES_M)
    return float(np.clip(on + math.copysign(further, with_it), 1, route.length - 1))


def _joins_two(piece: shapely.LineString, meets: Sequence[bool], whole: side_bridges.Way, shared: Counter) -> bool:
    """Whether a piece of a side road has the route (`meets`) or another road at each end. `shared`: how many roads each of the map's
    nodes is on. A city's streets are mapped in pieces of a few metres: without those, a road there had gaps, and the traffic no way on."""
    ends = [shapely.Point(p) for p, n in ((whole.line[0], whole.nodes[0]), (whole.line[-1], whole.nodes[-1])) if shared[n] > 1]
    return all(here or any(end.distance(shapely.Point(at)) < 0.01 for end in ends) for here, at in zip(meets, (piece.coords[0], piece.coords[-1])))


def _corners_filled(level: Level, roads: list[dict], height) -> list[dict]:
    """A road's picture ends square, so where two side roads go on from each other at a bend there's a wedge of grass between
    them. Returns a short piece round the outside of each such bend, which the game's traffic knows nothing of."""
    ends: dict[tuple, list] = {}
    for road in roads:
        n = np.array(road["nodes"])
        for a, b in ((n[0], n[1]), (n[-1], n[-2])):
            ends.setdefault((*a[:2].round(1), road["material"], road["renderPriority"]), []).append((math.atan2(b[1] - a[1], b[0] - a[0]), a))
    out = []
    for (*_, material, priority), here in ends.items():
        here.sort(key=lambda e: e[0])
        for (a, p), (b, q) in zip(here, [*here[1:], here[0]]):
            bend = (b - a) % (2 * math.pi) - math.pi  # over none, the two leave a wedge between them
            width = min(p[3], q[3])
            if 0 < bend < MOST_BEND and (wedge := width * math.tan(bend / 2)) > LEAST_WEDGE_M:
                reach = wedge / 2 + 1
                xy = p[:2] + reach * np.array([(math.cos(a), math.sin(a)), (0, 0), (math.cos(b), math.sin(b))])
                out.append(_decal_road(level, f"road_corner_{len(out) + 1}", xy, height(xy), width, material, -1.0, priority=priority))
    return out


def _side_bridges(scene: Scene, bridges: list[side_bridges.Bridge], roads: list[np.ndarray], ground_z: Callable[[np.ndarray], np.ndarray],
                  routes: Sequence[headroom.Road] = ()) -> Scene:
    """What the side roads' bridges are made of. `roads`: every other road, with its width: no column stands on one, nor on a lower
    bridge. `routes`: the routes' own bridges, whose footways a car can drive on too."""
    wider = side_bridges.tapers(bridges, roads)
    asphalt = side_bridges.Asphalt([*((n[:, :2], n[:, 2], n[:, 3]) for n in roads), *map(side_bridges.tapered, bridges, wider),
                                    *((d.line, d.top, 2 * (d.lanes(d.line) + crossing_roads.KERB_M)) for d in routes)])
    below = np.array([shapely.buffer(shapely.LineString(n[:, :2]), float(n[:, 3].max()) / 2) for n in roads], object)
    tree = shapely.STRtree(below)
    decks_ = [shapely.buffer(shapely.LineString(b.line), b.width / 2) for b in bridges]
    made: dict[str, list] = {SIDE_BRIDGE: [], crossing_roads.CONCRETE: [], crossing_roads.RAIL_MATERIAL: []}
    for b, mine, more, lap, own in zip(side_bridges.opened(bridges, wider), decks_, wider, side_bridges.laps(bridges), bridges):
        lower = [theirs for o, theirs in zip(bridges, decks_) if o is not own and theirs.intersects(mine) and side_bridges.higher(b, o)]
        near = below[tree.query(mine, "dwithin", 2 * side_bridges.PIER_OFF_M)]
        for kind, some in zip(made, side_bridges.pieces(b, shapely.union_all([*near, *lower]), (asphalt, ground_z), more, lap)):
            made[kind] += some
    look = {SIDE_BRIDGE: "asphalt", crossing_roads.CONCRETE: crossing_roads.CONCRETE_TEXTURE, crossing_roads.RAIL_MATERIAL: "steel"}
    here = LocalFrame(0, 0, 0)  # they're in the level's axes already
    return Scene(scene.frame, [m for kind, some in made.items() for m in decks.meshes(f"SIDE_BRIDGE_{kind.upper()}", kind, some, here)],
                 {k: scene.materials.get(k, Material(k, texture=t)) for k, t in look.items()}, textures=scene.textures)


def _openings(scene: Scene, roads: list[dict], land: Land) -> tuple[Scene, shapely.Geometry | None, fair.Rises | None]:
    """An opening for each of the side `roads` that something of the track's lies across, as shapes, and where what's laid there
    is cut away for them. And how the ground rises or falls for the roads to run on to them."""
    sealed, shut = [], []
    for m in scene.meshes:
        if len(m.triangles) and (_laid(m) or _own(m)):
            tri = _own_ground(land, m) if m.name in land.over else np.zeros((0, 3, 3)) if _own(m) else _corners([m])
            middles = tri.mean(axis=1)
            tri = tri[land.grid.inside(tri).all(axis=1) & (np.abs(middles[:, 2] - land.grid.height(land.top, middles)) < STANDS_M)]
            (sealed if _driven(m) else shut).append((tri, _own(m)))
    if not sealed or not shut:
        return Scene(scene.frame, [], {}), None, None
    whole = np.concatenate([t for t, _ in (*sealed, *shut)])
    road, closed, top = (validate._Cover(t[:, :, [0, 2, 1]]) for t in (
        np.concatenate([t for t, _ in sealed]), np.concatenate([t for t, own in shut if not own]), whole))
    plan = shapely.polygons(np.concatenate([t for t, _ in sealed])[:, :, :2])
    near = shapely.STRtree(plan)

    def floor(xy: np.ndarray) -> np.ndarray:
        return land.grid.height(land.z, xy)

    def sealed_near(shape) -> shapely.Geometry:
        return shapely.buffer(shapely.union_all(plan[near.query(shape, predicate="intersects")]), 0.02)
    shapes: dict[str, list] = {SIDE_BRIDGE: [], SIDE_GRAVEL: []}
    strips = []  # of the roads themselves, from a little before
    for o in roads:
        if o["name"].startswith("road_") and o["drivability"] > 0 and _on_ground(o):
            line, width = np.array(o["nodes"])[:, :2], o["nodes"][0][3]
            for a, b in openings.runs(line, lambda xy: np.isfinite(closed.top(xy)), lambda xy: np.isfinite(road.top(xy)), width):
                along = shapely.buffer(shapely.ops.substring(shapely.LineString(line), a, b), width + 5 * openings.ROUND_M)
                shapes[SIDE_GRAVEL if o["material"].endswith("gravel") else SIDE_BRIDGE].append(openings.outline(line, a, b, width, sealed_near(along)))
                strips.append(shapely.buffer(shapely.ops.substring(shapely.LineString(line), max(a - width, 0), b), width / 2 - 0.1, cap_style="square"))
    pieces: dict[str, list[decks.Piece]] = {}
    cut, paved, of_way = [], shapely.Polygon(), shapely.STRtree(strips)
    for kind, some in shapes.items():  # those that overlap are one, and gravel ends where there's asphalt
        whole = shapely.difference(shapely.union_all([shapely.buffer(p, 0.01) for p in some if p is not None]), paved)
        paved = shapely.buffer(whole, 0.01)
        pieces[kind] = []
        for shape in shapely.get_parts(whole):
            if shape.area > 1 and (made := openings.opening(shape, sealed_near(shapely.buffer(shape, 2)), lambda xy: np.fmax(top.top(xy), floor(xy)), floor,
                                                                shapely.union_all([strips[k] for k in of_way.query(shape, predicate="intersects")]))):
                ups = np.tile([0.0, 0.0, 1.0], (len(made.pos), 1))
                pieces[kind].append(decks.Piece(made.pos, ups, made.pos[:, :2] / 4, made.tri))
                cut.append(made.cut)
    if not cut:
        return Scene(scene.frame, [], {}), None, None
    away, higher = shapely.union_all(cut), None
    if land.top is land.z:  # else the track's own ground lies over a coarser terrain and would have to go up too
        beside = shapely.polygons(np.concatenate([t for t, own in (*sealed, *shut) if not own])[:, :, :2])
        drawn = validate._Cover(np.concatenate([p.pos[p.tri] for some in pieces.values() for p in some])[:, :, [0, 2, 1]]).top
        higher = fair.Rises([np.array(o["nodes"], float) for o in roads if o["name"].startswith("road_") and o["drivability"] > 0 and _on_ground(o)
                             and away.intersects(shapely.LineString([n[:2] for n in o["nodes"]]))],
                            drawn, road.top, floor, shapely.STRtree(beside[~shapely.contains_properly(away, shapely.centroid(beside))]))
        for p in (p for some in pieces.values() for p in some):
            p.pos = p.pos + np.outer(higher.up(p.pos[:, :2]), [0, 0, 1])
    look = {SIDE_BRIDGE: "asphalt", SIDE_GRAVEL: "gravel_road"}
    here = LocalFrame(0, 0, 0)  # they're in the level's axes already
    return (Scene(scene.frame, [m for kind, some in pieces.items() for m in decks.meshes(f"1ROAD_OPEN_{kind.upper()}", kind, some, here)],
                  {k: scene.materials.get(k, Material(k, texture=t)) for k, t in look.items()}, textures=scene.textures), away, higher)


class Walls:
    """The walls of the track's houses, of these triangles."""

    def __init__(self, tri: np.ndarray):
        corners = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
        lies = np.hypot(*(corners[:, 0, :2] - corners[:, 1, :2]).T) > 0.01  # an upright one is a point in plan
        self.low, self.high = (np.repeat(f(tri[:, :, 2], axis=1), 3)[lies] for f in (np.min, np.max))
        self.ends = corners[lies][:, :, :2]
        self.edges = shapely.linestrings(self.ends)
        self._near = shapely.STRtree(self.edges)

    def on(self, nodes: np.ndarray, off_m: float, car_m: float = BONNET_M, sill_m: float = SILL_M) -> np.ndarray:
        """Which of them would stop a car this high on the road through `nodes`, no further than `off_m` from its middle. It gets over
        what's no higher than `sill_m`."""
        line = shapely.LineString(nodes[:, :2])
        hit = self._near.query(shapely.buffer(line, off_m, cap_style="flat"), predicate="intersects")
        s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
        z = np.interp(shapely.line_locate_point(line, shapely.centroid(self.edges[hit])), s, nodes[:, 2])
        return hit[(self.low[hit] < z + car_m) & (self.high[hit] > z + sill_m)]


def _standing(meshes: Iterable[Mesh]) -> Walls:
    """What stands in a side road's way: the walls of the houses, the legs of the pylons and poles that carry power, and platforms."""
    return Walls(_corners(m for m in meshes if m.name.startswith((WALLS, *BESIDE_ROADS))))


def _with_decks(nodes: np.ndarray, decks: Sequence[side_bridges.Bridge], floor: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """The `floor` under a road with these `nodes`, which tells how high it is at points, with those of the `decks` that begin on that
    road before its own end. Beside one the ground can be metres further down."""
    line = shapely.LineString(nodes[:, :2])
    near = [b for b in decks if shapely.distance(line, shapely.LineString(b.line)) < 1]
    # By points a metre apart, as a deck that goes on over a road by a few metres has only the last of its nodes on it.
    s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
    on = np.unique(np.concatenate([s, np.arange(0, s[-1], 1.0)])) if near else s
    on = np.column_stack([np.interp(on, s, nodes[:, k]) for k in range(3)])
    mine = [b for b in near if (np.abs(b.height(on) - on[:, 2]) < side_bridges.MEETS_M).any()]
    if not mine:
        return floor

    def deck(b: side_bridges.Bridge, xy: np.ndarray, off_m: float) -> np.ndarray:
        """How high it is, NaN beside it and past its ends."""
        whole = shapely.LineString(b.line)
        along = shapely.line_locate_point(whole, shapely.points(xy[:, :2]))
        return np.where((along > 0) & (along < whole.length), b.height(xy, off_m), np.nan)

    def at(xy: np.ndarray) -> np.ndarray:
        z, to = floor(xy), shapely.line_locate_point(line, shapely.points(xy[:, :2]))
        own, middle = np.interp(to, s, nodes[:, 2]), shapely.get_coordinates(shapely.line_interpolate_point(line, to))
        # A ramp ends on the route's own bridge, high over the ground: it's as high as itself there.
        z = np.where((own - floor(middle) > beds.DECK_M) & np.all([np.isnan(deck(b, middle, 1.0)) for b in mine], axis=0), own, z)
        for b in mine:
            up = deck(b, xy, b.width / 2 + side_bridges.BESIDE_M)
            z = np.where(np.isfinite(up), up, z)
        return z
    return at


def _between_houses(roads: list[dict], walls: Walls, known: set[str], ground_z: Callable[[np.ndarray], np.ndarray],
                    decks: Sequence[side_bridges.Bridge] = ()) -> list[dict]:
    """The side `roads`, those drawn on the ground as narrow as the gap between the houses, or between steps in the ground
    (`core.beamng.narrows`) and the `decks` they go on to, but for those whose own width the map knows, by name."""
    out, changed, stepped = [], 0, 0
    for o in roads:
        if o["name"].startswith("road_") and _on_ground(o) and o["name"] not in known:
            nodes = np.array(o["nodes"])
            steps = narrows.steps(nodes, _with_decks(nodes, decks, ground_z))
            made = narrows.between(nodes, np.concatenate([walls.ends[walls.on(nodes, nodes[:, 3].max() / 2)], steps]))
            if made is not nodes:
                changed, stepped = changed + 1, stepped + bool(len(steps))
                lanes = o["lanesLeft"], o["lanesRight"]
                while len(steps) and made[:, 3].min() < TIGHT_LANE_M * sum(lanes) and max(lanes) > 1:
                    lanes = _one_less(lanes)
                o = o | {"position": formats.rounded(made[0, :3]), "nodes": [formats.rounded(n) for n in made], "lanesLeft": lanes[0], "lanesRight": lanes[1]}
        out.append(o)
    if changed:
        log.info("side roads as narrow as the gap between the houses, or between steps in the ground: %d, %d by a step", changed, stepped)
    return _narrow_before(out, walls, known)


def _narrow_before(roads: list[dict], walls: Walls, known: set[str]) -> list[dict]:
    """The side `roads`, those of more lanes than one as narrow at their ends as the first of the road they go on as has room for
    (`core.beamng.narrows.before`). In Melbourne a road of four lanes became one of two 3 m before a tram stop's platform, and
    whoever was in its outer lane drove into the end of that."""
    ends = defaultdict(list)
    lines = [np.array(o["nodes"]) for o in roads]
    for k, o in enumerate(roads):
        if o["name"].startswith("road_"):
            for way in (1, -1):
                ends[tuple(np.round(lines[k][::way][-1, :2], 1))].append((k, way))
    out, changed = list(roads), 0
    for there in ends.values():
        for k, way in there:
            o, half = out[k], lines[k][::way][-1, 3] / 2
            if o["name"] in known or not _on_ground(o) or o["lanesLeft"] + o["lanesRight"] < 2:
                continue
            for j, its in there:
                on = lines[j][::-its]
                a, b = lines[k][::way][-1, :2] - lines[k][::way][-2, :2], on[1, :2] - on[0, :2]
                if j == k or a @ b < STRAIGHT_ON * np.hypot(*a) * np.hypot(*b):
                    continue
                near = shapely.get_coordinates(shapely.ops.substring(shapely.LineString(on[:, :2]), 0, half / narrows.MOVES))
                if len(near) < 2:
                    continue
                s = np.append(0, np.cumsum(np.hypot(*np.diff(on[:, :2], axis=0).T)))
                z = np.interp(np.append(0, np.cumsum(np.hypot(*np.diff(near, axis=0).T))), s, on[:, 2])
                hit = walls.on(np.column_stack([near, z]), half)
                made = narrows.before(np.array(o["nodes"])[::way], near, walls.ends[hit], o["lanesLeft"] + o["lanesRight"], PAST_WALL_M)
                if len(hit) and made[-1, 3] < 2 * half - 0.01:
                    changed += 1
                    o = out[k] = o | {"position": formats.rounded(made[::way][0, :3]), "nodes": [formats.rounded(n) for n in made[::way]]}
    if changed:
        log.info("side roads narrower towards an end, for what stands just past it: %d", changed)
    return out


def _seen_ground(land: Land, meshes: Iterable[Mesh]) -> Callable[[np.ndarray], np.ndarray]:
    """How high the ground is at points in the level's plan: the terrain's, and the track's own where that lies over it. A bank
    beside the route is between two of the terrain's posts, and a car hits it all the same."""
    tri = np.concatenate([np.zeros((0, 3, 3)), *(_corners([m])[land.over[m.name]] for m in meshes if m.name in land.over)])
    if not len(tri):
        return partial(land.grid.height, land.top)
    own = validate._Cover(tri[:, :, [0, 2, 1]])

    def at(xy: np.ndarray) -> np.ndarray:
        z = land.grid.height(land.top, xy)
        i = np.floor((xy - (land.grid.x0, land.grid.y0)) / land.grid.cell).astype(int).clip(0, land.grid.size - 1)
        on = land.covered[i[:, 1], i[:, 0]]
        top = own.top(xy[on])
        z[on] = np.where(np.isfinite(top), top, z[on])
        return z
    return at


def _one_less(lanes: tuple[int, int]) -> tuple[int, int]:
    """A lane less to either side, but for the last."""
    return tuple(max(n - 1, min(n, 1)) for n in lanes)


def _walled(roads: list[dict], walls: Walls, car_m: float = BONNET_M) -> dict[str, tuple[int, int] | None]:
    """The side `roads` in which a house's wall is in a car's way, by name: a covered street in a city, a ramp that comes out of a
    building, a street with a house's corner in it, or one between two houses. The track has the house as a whole. With each how many
    lanes there's room for, evenly over its width as the game has them, or None where there's no room for a car in every lane it needs."""
    def out_from_middle(half: np.ndarray, lanes: tuple[int, int]) -> np.ndarray:  # a car in its outermost lane
        return half - half / sum(lanes) + PAST_WALL_M

    out = {}
    for o in roads:
        if o["name"].startswith("road_") and o["drivability"] > 0:
            nodes = np.array(o["nodes"])
            was = lanes = o["lanesLeft"], o["lanesRight"]
            hit = walls.on(nodes, out_from_middle(nodes[:, 3].max() / 2, lanes), car_m)
            if len(hit):
                line, some = shapely.LineString(nodes[:, :2]), shapely.points(shapely.get_coordinates(shapely.segmentize(walls.edges[hit], 0.5)))
                s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
                room, half = shapely.distance(line, some), np.interp(shapely.line_locate_point(line, some), s, nodes[:, 3]) / 2
                while (out_from_middle(half, lanes) > room).any() and max(lanes) > 1:
                    lanes = _one_less(lanes)
                if (out_from_middle(half, lanes) > room).any():
                    out[o["name"]] = None
                elif lanes != was:
                    out[o["name"]] = lanes
    return out


def _across(roads: list[dict], meshes: Iterable[Mesh], through: shapely.Geometry) -> shapely.Geometry:
    """In plan, the lanes of the side `roads` that the traffic has, where one of the track's barriers, the `meshes`, stands across the
    middle of them or comes into them from the side: at a link between the two halves of a road, which leaves the route's bridge at its side,
    or a street beside the route's start. The ordinary track has nobody drive there. What of them is `through` a way has been cut open for a
    ramp."""
    tri = np.concatenate([np.zeros((0, 3, 3)), _corners(meshes)])
    barriers, out = Walls(tri[~shapely.contains_xy(through, *tri[:, :, :2].mean(axis=1).T)]), []
    for o in roads:
        if o["name"].startswith("road_") and o["drivability"] > 0:
            nodes = np.array(o["nodes"])
            line, half = shapely.LineString(nodes[:, :2]), float(nodes[:, 3].max()) / 2 + side_bridges.OFF_LANES_M
            if not len(near := barriers.on(nodes, half)):
                continue
            at = np.sort(shapely.line_locate_point(line, shapely.points(barriers.ends[near])), axis=1)
            s = np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T)))
            lanes = np.interp(at.mean(axis=1), s, nodes[:, 3]) / 2 - INTO_LANES_M
            inside = shapely.distance(line, barriers.edges[near]) < np.maximum(lanes, IN_THE_WAY_M)
            for a, b in _joined_up(at[inside] + (-ACROSS_M, ACROSS_M)):  # one at a flat angle is in its lanes for longer
                mine = at[(at[:, 1] > a) & (at[:, 0] < b)]
                out.append(shapely.buffer(shapely.ops.substring(line, max(mine.min() - 0.5, 0), mine.max() + 0.5), half, cap_style="flat"))
    return shapely.union_all(out)


def _joined_up(spans: np.ndarray) -> list[tuple[float, float]]:
    """The stretches from here to there, each two that overlap as one."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(map(tuple, spans.tolist())):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _into_a_bridge(roads: list[dict], meshes: Iterable[Mesh], lanes: dict[str, np.ndarray]) -> dict[str, None]:
    """The side `roads` on a bridge that run into the edge of another's or its barrier, the `meshes`, by name: the two meet, and the one
    is half a metre over the other, or as wide as both together. `lanes`: the middle of each, as high as its own deck is."""
    edges = Walls(np.concatenate([np.zeros((0, 3, 3)), _corners(meshes)]))
    return {o["name"]: None for o in roads if o["name"] in lanes and o["drivability"] > 0 and len(edges.on(lanes[o["name"]], IN_THE_WAY_M, sill_m=CLIMBS_M))}


def _under_bridges(roads: list[dict], meshes, through) -> dict[str, tuple[int, int] | None]:
    """The side `roads` on the ground in which a bridge's column, its side or its underside is in a car's way, as `_walled` has them. What
    of it is `through` a way has been cut open for a ramp."""
    tri = _corners(m for m in meshes if m.name.startswith(BRIDGES) and not m.material.startswith("road"))
    tri = tri[~shapely.contains_xy(through, *tri[:, :, :2].mean(axis=1).T)]
    return _walled([o for o in roads if _on_ground(o)], Walls(tri), ROOF_M)


def _folded(roads: list[dict]) -> set[str]:
    """The names of the side `roads` that go out and come back over themselves. The game can't make its map of the roads with one of those:
    there's no traffic then, no way shown to anywhere, and none of the places to start. A road round a block is no trouble to it."""
    out = set()
    for o in roads:
        if o["name"].startswith("road_") and o["drivability"] > 0:
            way = np.diff(nodes := np.array(o["nodes"])[:, :2], axis=0)
            way = way[np.hypot(*way.T) > 0.01]
            turns = np.abs((np.diff(np.degrees(np.arctan2(way[:, 1], way[:, 0]))) + 180) % 360 - 180)
            if np.hypot(*(nodes[-1] - nodes[0])) < SAME_PLACE_M and (turns > TURN_DEG).any():
                out.add(o["name"])
    return out


def _stepped(roads: list[dict], floors: Sequence[Callable[[np.ndarray], np.ndarray]] = (), decks: Sequence[side_bridges.Bridge] = ()) -> set[str]:
    """The names of the side `roads` that jump up or down somewhere, as no real one does: at a bank or a wall that the heights have in
    its way, or where the ground ends and a deck goes on. Or what's under a wheel there does, by every one of the `floors`, which tell
    how high it is at points, and the `decks`. The game's cars don't see it, and drive over the edge."""
    out = set()
    for o in roads:
        if o["name"].startswith("road_") and o["drivability"] > 0:
            along, up = np.hypot(*np.diff(nodes := np.array(o["nodes"]), axis=0).T[:2]), np.abs(np.diff(nodes[:, 2]))
            if ((up > STEP_M) & (up > STEEPEST * along)).any() or floors and _on_ground(o) and all(_over_a_step(nodes, _with_decks(nodes, decks, f)) for f in floors):
                out.add(o["name"])
    return out


def _over_a_step(nodes: np.ndarray, floor: Callable[[np.ndarray], np.ndarray]) -> bool:
    """Whether the `floor` rises or falls by over `KERB_M` within a metre along a road, where a wheel goes: up to half a metre from its
    sides."""
    line = shapely.LineString(nodes[:, :2])
    s = np.arange(0.0, line.length, 0.5)
    if len(s) < 3:
        return False
    at = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    way = np.gradient(at, axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    half = np.interp(s, np.append(0, np.cumsum(np.hypot(*np.diff(nodes[:, :2], axis=0).T))), nodes[:, 3])[:, None] / 2 - 0.5
    up = floor(np.concatenate([at + np.column_stack([-way[:, 1], way[:, 0]]) * half * side for side in np.linspace(-1, 1, 5)])).reshape(5, -1)
    return bool((np.abs(up[:, 2:] - up[:, :-2]) > KERB_M).any())


def _floor(land: Land, meshes: Sequence[Mesh], away: shapely.Geometry | None) -> Callable[[np.ndarray], np.ndarray]:
    """How high a wheel stands at points in the level's plan: on the terrain, or on what's laid over it. Only a road is where the
    openings for the side roads cut the rest `away`."""
    laid = [(_own_ground(land, m) if m.name in land.over else _corners([m]), _driven(m)) for m in meshes
            if len(m.triangles) and (_laid(m) or m.name in land.over)]

    def at(xy: np.ndarray) -> np.ndarray:
        z, low, high = land.grid.height(land.z, xy), xy.min(axis=0), xy.max(axis=0)
        cut = shapely.contains_xy(away, *xy.T) if away is not None else np.zeros(len(xy), bool)
        for whole, driven in laid:
            tri = whole[((whole[:, :, :2].max(axis=1) > low) & (whole[:, :, :2].min(axis=1) < high)).all(axis=1)]
            if len(tri):
                top = validate._Cover(tri[:, :, [0, 2, 1]]).top(xy)
                z = np.where((np.abs(top - z) < STANDS_M) & (~cut | driven), np.fmax(z, top), z)
        return z
    return at


def _ahead_of(before: set[str], roads: list[dict]) -> set[str]:
    """The names of the traffic's `roads` that lead only to one that's closed, of those it had `before`: a one-way street with no other
    way on, or a short piece of a two-way one. The game's cars drive to its end and stand there, and the next ones behind them. So it goes
    back from street to street, as far as a junction with another way."""
    lines, half = [shapely.LineString([n[:3] for n in o["nodes"]]) for o in roads], [max(n[3] for n in o["nodes"]) / 2 for o in roads]
    tree, out = shapely.STRtree(lines), set()
    opened = {k for k, o in enumerate(roads) if o["drivability"] > 0}
    closed = {k for k, o in enumerate(roads) if o["name"] in before} - opened

    def heading(k: int, s: float, way: int) -> np.ndarray:
        a, b = (np.array(lines[k].interpolate(min(max(t, 0.0), lines[k].length)).coords[0][:2]) for t in (s, s + 5.0 * way))
        return (b - a) / max(np.hypot(*(b - a)), 1e-9)

    def trapped(k: int, end: int) -> bool:
        """If the way on from a road's end (1), or from its start for who drives it the other way (-1), is closed, and there's no other."""
        at = lines[k].length if end > 0 else 0.0
        point, going, shut = lines[k].interpolate(at), -heading(k, at, -end), False
        for j in tree.query(point, "dwithin", max(half)).tolist():
            if j == k or j not in opened | closed or lines[j].distance(point) > half[j]:
                continue
            s, length = lines[j].project(point), lines[j].length
            if abs(lines[j].interpolate(s).z - point.z) > JOINED_M:  # it's over or under it, or closed for the step between them
                shut |= j in closed and min(point.distance(shapely.Point(lines[j].coords[e])) for e in (0, -1)) < 0.2
                continue
            near = min(1.0, length / 4)
            ways = [1] * (s < length - near) + [-1] * (s > near and not roads[j].get("oneWay"))
            if j in closed:
                shut = True
            elif any(going @ heading(j, s, way) > np.cos(np.radians(TURN_DEG)) for way in ways):
                return False
        return shut

    dead = closed
    while look := {j for k in dead for j in tree.query(lines[k], "dwithin", max(half)).tolist()}:
        dead = set()
        for k in look & opened:
            one = roads[k].get("oneWay")
            if roads[k]["name"].startswith("road_") and (one or lines[k].length < STUB_M) and any(trapped(k, end) for end in ((1,) if one else (1, -1))):
                dead.add(k)
        opened, closed, out = opened - dead, closed | dead, out | {roads[k]["name"] for k in dead}
    return out


def _to_a_car_park(roads: list[dict], mapped: Mapped, box: shapely.Geometry) -> set[str]:
    """The names of the traffic's `roads` that are one-way slip roads ending on no other road in the `box` the level has: at a
    service area or a car park, whose own ways the traffic doesn't know. A car that took one came to its end, and turned round on the
    motorway."""
    shared = Counter(itertools.chain.from_iterable(set(w.nodes) for w in mapped.ways))
    ends = tuple(f"road_{way.get('key', way['id'])}_" for way, w in zip(mapped.drawn, mapped.ways)
                 if way["tags"]["highway"].endswith("_link") and signals.is_one_way(way["tags"]) and shared[w.nodes[-1]] < 2
                 and box.contains(shapely.Point(w.line[-1])))
    return {o["name"] for o in roads if o["drivability"] > 0 and o["name"].startswith(ends)} if ends else set()


def _cut_off(roads: list[dict]) -> set[str]:
    """The names of the traffic's `roads` that lead nowhere: a short one that a building cuts off from the others, or one that the map's
    edge does. The game puts cars there too, and they stand still. Two are joined where a point of one lies on the other."""
    roads = [o for o in roads if o["drivability"] > 0]
    nodes = [np.array(o["nodes"]) for o in roads]
    if not nodes:
        return set()
    lines, half = np.array([shapely.LineString(n[:, :2]) for n in nodes]), np.array([n[:, 3].max() / 2 for n in nodes])
    along = [np.append(0, np.cumsum(np.hypot(*np.diff(n[:, :2], axis=0).T))) for n in nodes]
    every, of = np.concatenate(nodes), np.repeat(np.arange(len(nodes)), [len(n) for n in nodes])
    points = shapely.points(every[:, :2])
    at, on = shapely.STRtree(lines).query(points, "dwithin", half.max())
    near = (of[at] != on) & (shapely.distance(points[at], lines[on]) <= half[on])
    at, on = at[near], on[near]
    up = [np.interp(s, along[k], nodes[k][:, 2]) for k, s in zip(on, shapely.line_locate_point(lines[on], points[at]))]
    level = np.abs(every[at, 2] - np.array(up)) <= JOINED_M
    _, piece = connected_components(coo_matrix((np.ones(level.sum()), (of[at[level]], on[level])), shape=(len(roads),) * 2), directed=False)
    short = np.bincount(piece, shapely.length(lines)) < CUT_OFF_M
    short[piece[[not o["name"].startswith("road_") for o in roads]]] = False  # the route's own stays
    return {o["name"] for o, cut in zip(roads, short[piece]) if cut}


def _route_z(roads: list[OneRoad]) -> Callable[[np.ndarray], np.ndarray]:
    """How high the nearest route is beside points in plan."""
    routes = [shapely.LineString(r.route.xy) for r in roads]
    near = [line.simplify(0.1) for line in routes]  # a route has a point every metre: too many to measure to

    def z(xy: np.ndarray) -> np.ndarray:
        points = shapely.points(xy)
        each = np.array([np.interp(shapely.line_locate_point(line, points), r.route.s, r.route.z) for line, r in zip(routes, roads)])
        return each[np.array([shapely.distance(line, points) for line in near]).argmin(axis=0), np.arange(len(xy))]
    return z


def _nearest_roads(lines: list[np.ndarray], routes: list[np.ndarray], most_m: float) -> list[int]:
    """Which of the roads `lines`, in their order, are the nearest to the `routes` that come to no more than `most_m` together."""
    roads = np.array([shapely.LineString(line) for line in lines], dtype=object)
    long = shapely.length(roads) if len(roads) else np.zeros(0)
    if long.sum() <= most_m:
        return list(range(len(lines)))
    off = shapely.distance(roads, shapely.MultiLineString([shapely.simplify(shapely.LineString(xy), 5.0) for xy in routes]))
    order = np.argsort(off, kind="stable")
    return sorted(order[np.cumsum(long[order]) <= most_m].tolist())


def _way_layer(tags: dict) -> int:
    """How far up a way is among those that cross it, as the map has it."""
    level = tags.get("layer", "")
    return int(level) if re.fullmatch(r"-?[0-9]+", level) else int(tags.get("bridge", "no") != "no")


@dataclass
class Mapped:
    """OpenStreetMap's roads round a level, as each is `drawn` on the map and as its way in the level's axes."""
    drawn: list[dict]
    ways: list[side_bridges.Way]
    of_route: set[int]  # the points on the ways that a route takes
    theirs: set[int] = field(default_factory=set)  # the ways whose bridges over a route are its track's
    no_room: set[int] = field(default_factory=set)  # those on bridges that aren't drawn, by their place among the `ways`
    decks: list[side_bridges.Bridge] = field(default_factory=list)  # the side roads' own bridges, as they're drawn
    lanes: dict[str, np.ndarray] = field(default_factory=dict)  # by name, the middle of each side road on one, a point a metre, as high as the deck
    shut: set[int] = field(default_factory=set)  # the ways on ramps that no car gets along, by their place among the `ways`
    through: shapely.Geometry = field(default_factory=shapely.Polygon)  # where a ramp goes through the barrier of a route's own bridge
    cuts: int = 0  # in how many places a bridge has been cut
    whole: set[int] = field(default_factory=set)  # the map's own ids of those on bridges that aren't

    @classmethod
    def read(cls, roads: list[OneRoad], settings: Settings, region, grid: ground.Grid) -> Mapped:
        frame, to_xy = roads[0].scene.frame, region.to_xy()
        cx, cy = grid.x0 + np.array([0, grid.side]) + frame.e0, grid.y0 + np.array([0, grid.side]) + frame.n0
        lon, lat = region.to_lonlat().transform(cx[[0, 0, 1, 1]], cy[[0, 1, 0, 1]])
        data = region.read(osm_roads.for_bbox((min(lon), min(lat), max(lon), max(lat)), settings))
        at = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
        box = shapely.box(grid.x0 + 8, grid.y0 + 8, grid.x0 + grid.side - 8, grid.y0 + grid.side - 8)
        drawn, ways = [], []
        routed = {run.get("way_id") for r in roads for run in r.work.read_json("01_route", "runs.json")}
        of_route = {n for w in data["elements"] if w["type"] == "way" and w["id"] in routed for n in w["nodes"]}
        for way in data["elements"]:
            tags = way.get("tags", {})
            nodes = tuple(n for n in way.get("nodes", ()) if n in at)
            if way["type"] != "way" or len(nodes) < 2 or tags.get("tunnel", "no") not in ("no", "building_passage") or tags.get("highway", "").removesuffix("_link") not in SIDE_ROADS:
                continue
            line = np.column_stack(to_xy.transform(*np.array([at[n] for n in nodes]).T)) - (frame.e0, frame.n0)
            if tags.get("oneway") == "-1":  # against the way it's drawn
                line, nodes = line[::-1], nodes[::-1]
            drawn.append(way)
            # The route's own bridges are the track's.
            bridge = tags.get("bridge", "no") != "no" and way["id"] not in routed
            made = side_bridges.Way(line, nodes, _side_road(tags)[0], bridge and box.contains(shapely.LineString(line)),
                                    even=tags["highway"] == "motorway")
            ways.append(bridge and not made.bridge and side_bridges.cut_off(made, box, -way["id"]) or made)
        keep = _nearest_roads([w.line for w in ways], [r.route.xy for r in roads], MOST_KM * 1000)
        if len(keep) < len(ways):
            log.info("side roads furthest from the road that are left out: %d of %d", len(ways) - len(keep), len(ways))
        plans = [r.work.root / mesh_stage.STAGE / mesh_stage.CROSSING_ROADS for r in roads]
        theirs = {d["way_id"] for plan in plans if plan.exists() for d in json.loads(plan.read_text(encoding="utf-8"))["decks"]}
        return cls([drawn[i] for i in keep], [ways[i] for i in keep], of_route, theirs)

    def bridges(self, grid: ground.Grid, z: np.ndarray, roads: list[OneRoad], over: np.ndarray | None = None) -> list[side_bridges.Bridge]:
        """The decks that the side roads need over ground of the heights `z`, and over the water, which stands as high as `over`."""
        def least(xy: np.ndarray) -> np.ndarray:
            col, row = np.round((xy[:, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int).clip(0, grid.size - 1).T
            return np.nan_to_num(over[row, col] + ground.DRY_M, nan=-np.inf)

        half = max(float(np.max(r.sec["half_left"] + r.sec["half_right"])) for r in roads) / 2
        near, road_z = [shapely.LineString(r.route.xy).simplify(0.1) for r in roads], _route_z(roads)
        at = {n: xy for w in self.ways for n, xy in zip(w.nodes, w.line)
              if n in self.of_route and min(line.distance(shapely.Point(xy)) for line in near) < JOINS_M}
        found = side_bridges.find(self.ways, lambda xy: grid.height(z, xy), {n: (float(road_z(xy[None])[0]), half) for n, xy in at.items()},
                                  None if over is None else least)
        # One that leaves the route at a flat angle lies across its lanes for some way, and there no barrier may stand on them.
        for b in found:
            for n in {n for i in b.ways for n in self.ways[i].nodes} & at.keys():
                k = int(np.argmin(shapely.distance(near, shapely.Point(at[n]))))
                b.open_to = shapely.union(b.open_to, roads[k].route.lanes(at[n], LEAVES_M, BARRIER_OFF_M))
        layers = [_way_layer(way["tags"]) for way in self.drawn]
        routed = {i for i, w in enumerate(self.ways) if self.of_route.issuperset(w.nodes)}
        theirs = {i for i, way in enumerate(self.drawn) if way["id"] in self.theirs}
        up, level = (side_bridges.over_roads(found, self.ways, layers, lambda xy: grid.height(z, xy), routed | theirs, lift) for lift in (True, False))
        near = shapely.MultiLineString(near)
        out = [next((clear for b in each if (clear := self._clear_of(b, near, road_z, layers, routed)) is not None), None) for each in zip(up, level, found)]
        self.no_room = {i for b, clear in zip(found, out) if clear is None for i in b.ways}
        return [b for b in out if b is not None and b.needed]

    def with_room(self, bridges: list[side_bridges.Bridge], grid: ground.Grid, z: np.ndarray, roads: list[OneRoad]) -> list[side_bridges.Bridge]:
        """The `bridges`, with room for a car beside the others that run along them, and where one leaves another
        (`core.beamng.headroom`). The ways on them get as narrow as they are."""
        own, road_z, lines = [b for b in bridges if not self.is_theirs(b)], _route_z(roads), np.array([shapely.LineString(w.line) for w in self.ways], object)
        routes, tree, carried = [d for r in roads for d in _decks_of(r)], shapely.STRtree(lines), side_bridges.carrying(bridges)
        middles = [(shapely.LineString(r.route.xy), float(np.max(r.sec["half_left"] + r.sec["half_right"])) / 2 + 1) for r in roads]

        def crossed(b: side_bridges.Bridge) -> list[tuple[float, float, float]]:
            line, nodes = shapely.LineString(b.line), {n for i in b.ways for n in self.ways[i].nodes}
            others = [(lines[i], self.ways[i].width / 2 + 1, i) for i in tree.query(line, predicate="intersects").tolist() if i not in b.ways and not nodes & set(self.ways[i].nodes)]
            out = []
            for other, half, i in (*others, *((m, h, None) for m, h in ([] if nodes & self.of_route else middles))):
                for p in shapely.get_parts(shapely.intersection(line, other)):
                    if p.geom_type == "Point":
                        at = np.array([[p.x, p.y]])
                        up = [h for d in carried.get(i, ()) if np.isfinite(h := float(d.height(at, 3.0)[0]))]
                        out.append((float(shapely.line_locate_point(line, p)), half, float(road_z(at)[0]) if i is None else up[0] if up else float(grid.height(z, at)[0])))
            return out
        narrow = headroom.apart(own, routes, lambda b: max(sum(_side_road(self.drawn[i]["tags"])[2]) for i in b.ways))
        out, self.through, self.shut = headroom.level_with(narrow, [_all_of(r) for r in roads], crossed)
        changed = [sum(getattr(a, what) is not getattr(b, what) for a, b in zip(was, now)) for was, now, what in ((own, narrow, "width"), (narrow, out, "top"))]
        if any(changed) or self.shut:
            log.info("side roads' bridges as narrow as there's room for beside the next: %d; ramps that go on as high as the road they leave: %d, "
                     "and that can't: %d", *changed, len(self.shut))
        width = {i: b.width for b in out for i in b.ways}
        self.ways = [replace(w, width=min(w.width, width.get(i, w.width))) for i, w in enumerate(self.ways)]
        return [*out, *(b for b in bridges if self.is_theirs(b))]

    def _clear_of(self, b: side_bridges.Bridge, near, road_z, layers: list[int], routed: set[int]) -> side_bridges.Bridge | None:
        """The bridge as it can be drawn where it crosses a route. The heights are the ground's, which a motorway's ramps are far
        above: one that the map has over the route is lifted, and None is one with room neither over nor under it."""
        over = np.flatnonzero(shapely.distance(near, shapely.points(b.line)) < b.width / 2 + 1)
        if not len(over) or self.is_theirs(b) or {n for i in b.ways for n in self.ways[i].nodes} & self.of_route:
            return b
        road = road_z(b.line[over])
        up = b.top[over] - road
        if up.min() - side_bridges.DEPTH_M >= crossing_roads.CLEARANCE_M:
            return b
        at = shapely.MultiPoint(b.line[over])
        mine, its = (min(some, key=lambda i: at.distance(shapely.LineString(self.ways[i].line)), default=None) for some in (b.ways, routed))
        if its is not None and layers[mine] > layers[its]:
            for room in side_bridges.CLEAR_M[:-1]:
                if (higher := side_bridges.lifted(b, over, road, room)) is not None:
                    return higher
        return b if (-up).min() - crossing_roads.DECK_DEPTH_M >= crossing_roads.CLEARANCE_M else None

    def _cut(self, bridges: list[side_bridges.Bridge]) -> bool:
        """Makes a road on the ground of each stretch of the `bridges` that's level with a road it crosses. As a deck it was flat across
        while the ground wasn't, and cars stopped at a step of up to 0.9 m at its side. Returns whether there was any."""
        on = {i: b for b in bridges if b.level and not self.is_theirs(b) and self.whole.isdisjoint(self.drawn[i]["id"] for i in b.ways) for i in b.ways}
        drawn, ways = [], []
        for i, (way, whole) in enumerate(zip(self.drawn, self.ways)):
            parts = side_bridges.on_the_ground(on[i], whole, self._new_node) if i in on else [whole]
            for k, part in enumerate(parts):
                one = way if whole.bridge == part.bridge else way | {"tags": {a: b for a, b in way["tags"].items() if a not in ("bridge", "layer")}}
                drawn.append(one | {"key": way.get("key", 10 ** 12 + way["id"]) * 100 + k} if len(parts) > 1 else one)  # as no way of the map's is called
                ways.append(part)
        self.drawn, self.ways = drawn, ways
        return bool(on)

    def _without_room(self) -> set[int]:
        """The map's own ids of the ways on bridges with no room over a route or under it."""
        return {self.drawn[i]["id"] for i in self.no_room}

    def _new_node(self) -> int:
        self.cuts += 1
        return -10 ** 9 - self.cuts

    def is_theirs(self, b: side_bridges.Bridge) -> bool:
        """Whether the bridge is one of a route's own track."""
        return bool(self.theirs & {self.drawn[i]["id"] for i in b.ways})

    def on_land(self, beside: float):
        """Where a side road runs on the ground, in plan, and as far as `beside` past its edges: a causeway through a lake, say."""
        fords = {i for i, way in enumerate(self.drawn) if way["tags"].get("ford", "no") != "no"}
        return shapely.union_all([shapely.buffer(shapely.LineString(w.line), w.width / 2 + beside) for i, w in enumerate(self.ways)
                                  if not w.bridge and i not in fords])

    def beds(self, grid: ground.Grid, z: np.ndarray, roads: list[OneRoad], over: np.ndarray | None = None) -> beds.Beds:
        """The side roads that lie on the ground, of the heights `z`, for it to be levelled across under them. So does a bridge
        whose own top is in the heights, from here on. Not beside the routes, whose own ground is as the track has it."""
        found, rounds = self.bridges(grid, z, roads, over), 0
        while rounds < 3:  # one that's shorter for it can have less room over the next road
            uncut, shut = (self.drawn, self.ways), self._without_room()
            if not self._cut(found):
                break
            found = self.bridges(grid, z, roads, over)
            if lost := self._without_room() - shut - self.whole:  # it climbed over the route from there, and can't from further on
                (self.drawn, self.ways), self.whole = uncut, self.whole | lost
                found = self.bridges(grid, z, roads, over)
            else:
                rounds += 1
        up = {i for b in found for i in b.ways}
        down = {i for i, w in enumerate(self.ways) if w.bridge} - up
        # One that there's no room for is still a bridge to those it meets, or a viaduct came down to the ground where its ramp does.
        self.ways = [replace(w, bridge=False) if i in down - self.no_room else w for i, w in enumerate(self.ways)]
        # A road that meets the route is level as far as its edge there. Another ends as far off as the route is wide anywhere: by a street's
        # bridge over the route its ends lie on the bank of the route's cutting, and went down it.
        meets = apart = shapely.box(grid.x0, grid.y0, grid.x0 + grid.side, grid.y0 + grid.side)
        for r in roads:
            half = float(np.max(r.sec["half_left"] + r.sec["half_right"])) / 2
            apart = shapely.difference(apart, shapely.buffer(shapely.LineString(r.route.xy).simplify(0.1), half + TRACK_OFF_M))
            meets = shapely.difference(meets, r.route.lanes(r.route.xy[0], np.inf, TRACK_OFF_M))
        shapely.prepare([apart, meets])
        # Nor has a road a bed where a bridge goes on over it, down the bank: levelled, that was a road 20 % steep, and no bank to end the bridge at.
        under: dict[int, list] = defaultdict(list)
        for b in found:
            for i in b.onto:
                under[i].append(shapely.buffer(shapely.LineString(b.line), 1.0, cap_style="flat"))
        lines = []
        for i, (way, whole) in enumerate(zip(self.drawn, self.ways)):
            line, region = shapely.LineString(whole.line), apart if self.of_route.isdisjoint(whole.nodes) else meets
            if i in under:
                line = shapely.difference(line, shapely.union_all(under[i]))
            if (i in down or way["tags"].get("bridge", "no") == "no") and region.intersects(line):
                parts = [line] if region.contains(line) else shapely.get_parts(shapely.intersection(line, region))
                lines += [(shapely.get_coordinates(part), whole.width) for part in parts if part.geom_type == "LineString"]
        return beds.Beds.of(lines, float(np.clip(grid.cell / 2, beds.EVERY_M, beds.EVERY_AT_MOST_M)))


def _clear_the_decks(found: list[side_bridges.Bridge], scenes: list[Scene], ground_z: Callable[[np.ndarray], np.ndarray],
                     routes: Sequence[headroom.Road] = ()) -> bool:
    """Lifts the track's footbridges over the side roads' bridges, and lowers the buildings under these (`core.beamng.headroom`), and under
    the `routes`' own beside them. Returns whether any building was."""
    if not found:
        return False
    meshes = [m for s in scenes for m in s.meshes if len(m.triangles)]
    structures: dict[str, list[Mesh]] = {}
    for m in meshes:
        if at := re.match(r"FOOTBRIDGE_\d+_", m.name):
            structures.setdefault(at[0], []).append(m)
    lifted = 0
    for its in structures.values():
        soffit = _corners(m for m in its if "_SOFFIT" in m.name)
        if len(soffit) and (up := headroom.raised(soffit, found)) is not None:
            lifted += 1
            for m in its:
                _lift(m, headroom.lift(from_ac(np.asarray(m.positions, float)), soffit, up, ground_z))
    houses = [m for m in meshes if m.name.startswith("BUILDING_")]
    low = headroom.lowered(_corners(m for m in houses if m.name.startswith(WALLS)), _corners(m for m in houses if not m.name.startswith(WALLS)), found, routes)
    for m in houses if low else ():
        pos = from_ac(np.asarray(m.positions, float))
        z, keep = headroom.under(pos, np.asarray(m.triangles), low)
        _lift(m, z - pos[:, 2])
        m.triangles = np.asarray(m.triangles)[keep]
    if lifted or low:
        log.info("under and over the side roads' bridges: %d footbridges lifted, %d buildings lowered", lifted, len(low))
    return bool(low)


def _down_the_wall(m: Mesh, down: np.ndarray) -> None:
    """The picture on a wall whose lower corners are about to go `down` goes on down it, and isn't stretched. The plain band at the foot of
    a storey's picture is stretched, as there's another storey past it."""
    if not down.any():
        return
    edge = np.asarray(m.triangles)[:, [[0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2]]].reshape(-1, 2)
    pos, uv = np.asarray(m.positions, float), np.array(m.uvs)
    low, high = edge[(down[edge[:, 0]] != 0) & (down[edge[:, 1]] == 0)].T
    up = pos[high] - pos[low]
    plain = np.isclose(uv[low, 1], buildings.PLINTH_V[1]) & np.isclose(uv[high, 1], buildings.PLINTH_V[0])
    k = (np.abs(up[:, [0, 2]]).max(axis=1) < 0.001) & (up[:, 1] > 0.01) & ~plain  # straight up the wall
    low, high, up = low[k], high[k], up[k]
    uv[low, 1] += (uv[high, 1] - uv[low, 1]) / up[:, 1] * down[low]
    m.uvs = uv


def _feet_down(meshes: Sequence[Mesh], ground_z: Callable[[np.ndarray], np.ndarray]) -> int:
    """Lowers the foot of each house's walls into the ground where it hung over it. It's as low as the height data is round the house, and
    what's seen there can lie lower: ground that's drawn with wider gaps between its points, or a river's bed. Returns how many."""
    walls = [m for m in meshes if m.name.startswith(WALLS) and len(m.triangles)]
    if not walls:
        return 0
    pos = [from_ac(np.asarray(m.positions, float)) for m in walls]
    first = np.cumsum([0, *map(len, pos)])
    whole, tri = np.concatenate(pos), np.concatenate([np.asarray(m.triangles) + k for m, k in zip(walls, first)])
    _, corner = np.unique(np.round(whole[:, :2] * 50).astype(np.int64), axis=0, return_inverse=True)
    corner, n = corner.ravel(), int(corner.max()) + 1
    a, b, c = corner[tri].T
    _, of = connected_components(coo_matrix((np.ones(2 * len(tri)), (np.append(a, b), np.append(b, c))), (n, n)), directed=False)
    house = of[corner]
    foot, low = np.full(of.max() + 1, np.inf), np.full(of.max() + 1, np.inf)
    np.minimum.at(foot, house, whole[:, 2])
    at = np.flatnonzero(whole[:, 2] < foot[house] + 0.05)
    under = np.nan_to_num(ground_z(whole[at, :2]), nan=np.inf)
    np.minimum.at(low, house[at], under)
    top = np.full(len(foot), -np.inf)
    np.maximum.at(top, house, whole[:, 2])
    hangs = (low < foot) & (top - foot > GABLE_M)
    # A chimney's walls are a thing of their own, and stand on the house whose outline they're in.
    order = np.argsort(house, kind="stable")
    outline = shapely.convex_hull(shapely.multipoints(whole[order, :2], indices=house[order]))
    hangs &= shapely.area(outline) > INSIDE_M2
    up = np.flatnonzero(hangs)
    on, under_it = shapely.STRtree(outline).query(shapely.centroid(outline[up]), predicate="intersects")
    hangs[up[on[foot[under_it] < foot[up[on]] - 1]]] = False
    down = np.zeros(len(whole))
    down[at] = np.where(hangs, low - buildings.SINK_M - foot, 0)[house[at]]
    for m, k, z in zip(walls, first, first[1:]):
        _down_the_wall(m, down[k:z])
        _lift(m, down[k:z])
    return int(np.unique(house[at][hangs[house[at]]]).size)


def _decks_of(r: OneRoad) -> list[headroom.Road]:
    """The route's own bridges, as roads beside those of the side roads."""
    on = np.flatnonzero(np.diff(np.r_[0, np.asarray(r.c["bridge"], int), 0])).reshape(-1, 2) if "bridge" in r.c else []
    top, out = None, []
    for a, z in on:
        if z - a > 1:
            top = top or _road_top(r.scene)
            wide = (r.sec["half_left"] + r.sec["half_right"])[a:z] / 2
            half = float(wide.max())
            out.append(headroom.Road(r.route.xy[a:z], r.route.z[a:z], half, half + crossing_roads.KERB_M + crossing_roads.PARAPET_W, JOINS_M / 4, top, half - wide))
    return out


def _all_of(r: OneRoad) -> headroom.Road:
    """The whole of the route, for the side roads' bridges that end on it: one that leaves where the route's own bridge starts can lie along
    the last of the route on the ground."""
    wide = (r.sec["half_left"] + r.sec["half_right"]) / 2
    half = float(wide.max())
    return headroom.Road(r.route.xy, r.route.z, half, half + crossing_roads.KERB_M + crossing_roads.PARAPET_W, JOINS_M / 4, _road_top(r.scene), half - wide)


def _roads(level: Level, roads: list[OneRoad], mapped: Mapped, region, land: Land, title: str,
           walls: Walls) -> tuple[list[dict], dict, list[street_names.Street], Scene]:
    """Each route, unseen under its own mesh, and the mapped roads round them, drawn on the ground and no wider than there's room between
    the houses' `walls`. Returns the objects, the side roads as GeoJSON (they're OpenStreetMap's), every street's name, and the side
    roads' bridges."""
    folder, frame, grid = "art/road", roads[0].scene.frame, land.grid
    clear = Image.new("L", (16, 16), 0)
    unseen = level.material(folder, formats.material(
        f"{level.name}_unseen", level.picture("unseen", Image.new("RGB", (16, 16), (128, 128, 128)), folder),
        opacity=level.picture("unseen_o", clear, folder, "data"), alpha_ref=255, blend=True))
    seal = level.material(folder, formats.material(
        f"{level.name}_side_road", level.picture("side_road", _drawn("asphalt"), folder), roughness=0.9) | formats.LAID)
    loose = level.material(folder, formats.material(
        f"{level.name}_side_road_gravel", level.picture("side_road_gravel", _drawn("gravel_road_narrow"), folder), roughness=0.95) | formats.LAID)
    routes, joins, out = [shapely.LineString(r.route.xy) for r in roads], [[] for _ in roads], []
    lonlat = region.to_lonlat()
    box = shapely.box(grid.x0 + 8, grid.y0 + 8, grid.x0 + grid.side - 8, grid.y0 + grid.side - 8)
    near = [route.simplify(0.1) for route in routes]  # a route has a point every metre: too many to measure to
    leads = [(k, lead) for k, r in enumerate(roads) for lead in r.leads]
    for i, (k, lead) in enumerate(leads):  # from the middle of one road to where the next begins
        joins[k].append(routes[k].project(shapely.Point(lead[0, :2])))
        out.append(_decal_road(level, f"lead_{i + 1}", lead[:, :2], lead[:, 2], np.round(lead[:, 3], 1), unseen, 1.0, over_objects=True, priority=1))
    beside = shapely.buffer(shapely.MultiLineString([*near, *(lead[:, :2] for _, lead in leads)]), JOINS_M / 2)
    shapely.prepare(beside)
    features, named, known = [], [], set()
    bridges, road_z = mapped.with_room(mapped.bridges(grid, land.top, roads, ground.under_water(land.top, land.water, land.sea)), grid, land.top, roads), _route_z(roads)
    drawn, ways, of_route = mapped.drawn, mapped.ways, mapped.of_route
    shared = Counter(itertools.chain.from_iterable(set(whole.nodes) for whole in ways))
    mapped.decks = own = [b for b in bridges if not mapped.is_theirs(b)]
    carried = side_bridges.carrying(bridges)
    for w, (way, whole) in enumerate(zip(drawn, ways)):
        tags, line = way["tags"], shapely.LineString(whole.line)
        which = tags["highway"].removesuffix("_link")
        used = -1.0 if w in mapped.shut else SIDE_ROADS[which]
        width, gravel, lanes = _side_road(tags)
        width = min(width, whole.width)
        met = shapely.points(whole.line[[n in of_route for n in whole.nodes]])

        def heights(xy: np.ndarray) -> np.ndarray:
            z = grid.height(land.top, xy)
            for b in reversed(carried.get(w, ())):  # its own deck over the others that go on to it
                up = b.height(xy)
                z = np.where(np.isfinite(up), up, z)
            return z

        def clear(part) -> bool:
            xy = shapely.get_coordinates(shapely.segmentize(part, 1.0))
            return bool((np.abs(heights(xy) - road_z(xy)) > APART_M).all())
        pieces = []
        for part in shapely.get_parts(shapely.intersection(line, box)):
            if part.geom_type == "LineString":
                pieces += _cut_where_met(part, shapely.line_locate_point(part, met[shapely.distance(part, met) < 0.01]), beside, clear) if (
                    beside.intersects(part)) else [(part, False, False)]
        on_bridge = w in carried and w in carried[w][0].ways
        for i, (piece, *meets) in enumerate(pieces):
            meets = _meets_once(piece, meets, routes)
            if piece.length < SHORT_M and not on_bridge and (piece.length < LEAST_PIECE_M or not _joins_two(piece, meets, whole, shared)):
                continue
            if called := tags.get("name") or road_guide.named(tags)[1]:
                named.append((called, which, piece, width))
            nodes = _nodes(piece)
            z = heights(nodes)
            back = min(COMES_M, piece.length)
            for end in (0, -1):  # it meets the route in the middle, as the real one's centre line does, and as high as it is there
                p = shapely.Point(nodes[end])
                k = int(np.argmin(shapely.distance(near, p)))
                if meets[end] and routes[k].distance(p) < JOINS_M:
                    ahead = shapely.get_coordinates(p)[0] - shapely.get_coordinates(piece.interpolate(-back if end else back))[0]
                    there = met[int(np.argmin(shapely.distance(met, p)))] if on_bridge and len(met) else None  # as its deck goes
                    joins[k].append(_merges(routes[k], p, ahead) if there is None or there.distance(p) > MERGES_M else routes[k].project(there))
                    middle = shapely.get_coordinates(routes[k].interpolate(joins[k][-1]))
                    nodes, z = (np.concatenate(some if end == 0 else some[::-1]) for some in ((middle, nodes), (road_z(middle), z)))
            if on_bridge:
                on = _nodes(piece, 1.0)
                mapped.lanes[f"road_{way.get('key', way['id'])}_{i}"] = np.column_stack([on, heights(on)])
            if tags.get("width"):
                known.add(f"road_{way.get('key', way['id'])}_{i}")
            out.append(_decal_road(level, f"road_{way.get('key', way['id'])}_{i}", nodes, z, width, unseen if on_bridge else loose if gravel else seal, used,
                                   lanes=lanes, limit=_limit(tags, region.rules.mph), over_objects=on_bridge or _over_a_mesh(land, nodes, width) or _over_a_deck(carried.get(w, ()), nodes, grid.height(land.top, nodes)),
                                   priority=LOOSE_OVER if gravel else SEAL_OVER))
            glon, glat = lonlat.transform(nodes[:, 0] + frame.e0, nodes[:, 1] + frame.n0)
            features.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
                [round(float(a), 7), round(float(b), 7)] for a, b in zip(glon, glat)]},
                "properties": {"osm_way": way["id"], "name": tags.get("name", ""), "highway": tags["highway"],
                               "width_m": width, "license": "ODbL-1.0"}})
    streets = [_named(r.work, r.c, r.sec, frame, title, [] if k else named) for k, r in enumerate(roads)]
    out = _between_houses(out, walls, known, _seen_ground(land, [m for r in roads for m in r.scene.meshes]), own)
    out += _corners_filled(level, [o for o in out if _on_ground(o)], lambda xy: grid.height(land.top, xy))
    layouts, at = _layout_roads(level, roads[0].route, roads[0].ways, unseen)
    joins[0] += at
    out = [o for k, r in enumerate(roads) for o in _route_roads(level, r.work, r.c, r.sec, frame, joins[k], unseen, f"route{r.key}")] + layouts + out
    log.info("side roads: %d, with %d bridges of their own", len(features), len(own))
    return (out, {"type": "FeatureCollection", "features": features}, list(itertools.chain(*streets[1:], streets[0])),
            _side_bridges(roads[0].scene, own, [np.array(o["nodes"]) for o in out if o["material"] != unseen or not o["name"].startswith("road_")],
                          lambda xy: grid.height(land.top, xy), [d for r in roads for d in _decks_of(r)]))


def _side_lines(level: Level, roads: list[OneRoad], drivable: list[dict], mapped: Mapped, region, bridges: Scene) -> tuple[list[dict], list[dict]]:
    """The lines painted on the sealed side roads (`core.beamng.side_lines`): on the ground each is a narrow road of its own that
    the game's traffic knows nothing of, and those on the roads' own `bridges` are one shape, a little over them. Returns both."""
    ranks = list(reversed(SIDE_ROADS))
    known = [side_lines.Road(whole.line, whole.nodes, whole.width, len(ranks) - 1 - ranks.index(way["tags"]["highway"].removesuffix("_link")),
                             way["tags"].get("name", "")) for way, whole in zip(mapped.drawn, mapped.ways)]
    arms, of_way = side_lines.meetings(known), {str(way.get("key", way["id"])): k for k, way in enumerate(mapped.drawn)}
    near = [shapely.LineString(r.route.xy).simplify(0.1) for r in roads]
    half = [float(np.max(r.sec["half_left"] + r.sec["half_right"])) / 2 for r in roads]
    rules, out, over = region.rules.centre, [], []
    top = _road_top(bridges, re.compile(f"SIDE_BRIDGE_{SIDE_BRIDGE.upper()}"))
    for o in drivable:
        found = re.fullmatch(r"road_(\d+)_\d+", o["name"])
        if not found or found[1] not in of_way:
            continue
        k = of_way[found[1]]
        tags, nodes = mapped.drawn[k]["tags"], np.array(o["nodes"])
        width, gravel, _ = _side_road(tags)
        if gravel or not (paint := side_lines.across(tags, width, _lanes(tags, width), rules)):
            continue
        line, xy = shapely.LineString(nodes[:, :2]), nodes[:, :2]
        gaps: tuple[list, list, list] = ([], [], [])
        for i, n in enumerate(known[k].nodes):
            if n in arms and line.distance(p := shapely.Point(known[k].line[i])) < 0.05:
                for at in {0.0, line.length} if line.is_ring and p.distance(shapely.Point(xy[0])) < 0.05 else {line.project(p)}:
                    for gap, far in zip(gaps, side_lines.stops(known, arms[n], k, i)):
                        gap.append((at - far, at + far))
        for at, end in ((0.0, xy[0]), (line.length, xy[-1])):  # where it meets a route, it's in the middle of that
            for route, wide in zip(near, half):
                if route.distance(shapely.Point(end)) < 0.2:
                    m = np.arange(0.0, min(line.length, MERGES_M + JOINS_M))  # one that comes in beside it is over it for longer
                    beside = shapely.distance(route, shapely.line_interpolate_point(line, np.abs(at - m))) < wide + LINES_OFF_M
                    far = len(m) if beside.all() else int(np.argmin(beside))
                    for gap in gaps:
                        gap.append((at - far, at + far))
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        tight = np.flatnonzero(nodes[:, 3] < min(TIGHT_LANE_M * sum(_lanes(tags, width)), width - 0.01))  # no room for every lane: its edges alone
        gaps[1].extend((s[max(i - 1, 0)], s[min(i + 1, len(s) - 1)]) for i in tight)
        for aside, how in paint:
            moved, gap = side_lines.beside(xy, aside * nodes[:, 3:4] / width), gaps[1 if abs(aside) < width / 2 - 2 * side_lines.EDGE_INSET_M else 0 if aside > 0 else 2]
            for a, b in side_lines.kept(line.length, gap):
                if not _on_ground(o):
                    at = np.linspace(a, b, max(math.ceil(b - a), 1) + 1)
                    over.append(_strip(np.column_stack([np.interp(at, s, c) for c in (*moved.T, nodes[:, 2])]), at - a, how, top, _line(level, how)))
                    continue
                at = np.concatenate([[a], s[(s > a + 1) & (s < b - 1)], [b]])
                part = np.column_stack([np.interp(at, s, c) for c in (*moved.T, nodes[:, 2])])
                out.append(_decal_road(level, f"line_{found[1]}_{len(out) + 1}", part[:, :2], part[:, 2], 2 * how.width, _line(level, how), -1.0,
                                       over_objects=o["overObjects"], priority=LINES_OVER)
                           | {"textureLength": round(how.mark + how.gap, 2), "distanceFade": LINES_SEEN_M})
    if not over:
        return out, []
    shape, middle = "art/shapes/world/side_bridge_lines.dae", np.mean([p.pos.mean(axis=0) for p in over], axis=0)
    for p in over:
        p.pos = p.pos - middle
    level.put(shape, formats.dae([(1, over)]))
    return out, [{"class": "TSStatic", "name": "side_bridge_lines", "shapeName": level.path(shape), "position": formats.rounded(middle),
                  "rotationMatrix": formats.turned(0), "scale": [1, 1, 1], "collisionType": "None", "decalType": "None"}]


def _strip(line: np.ndarray, along: np.ndarray, how: side_lines.Paint, top: Callable, paint: str) -> formats.Part:
    """A painted line over a bridge, whose road is as high as `top` says. `along`: how far along the paint each point is."""
    sides, n = [side_lines.beside(line[:, :2], d) for d in (how.width, -how.width)], len(line)
    pos = np.concatenate([np.column_stack([xy, np.where(np.isfinite(z := top(xy)), z, line[:, 2]) + LINE_UP_M]) for xy in sides])
    a = np.arange(n - 1)
    return formats.Part(paint, pos, np.tile([0.0, 0.0, 1.0], (2 * n, 1)), np.column_stack([np.repeat([0.0, 1.0], n), np.tile(along / (how.mark + how.gap), 2)]),
                        np.concatenate([np.column_stack([a, a + n, a + 1]), np.column_stack([a + 1, a + n, a + n + 1])]))


def _line(level: Level, how: side_lines.Paint) -> str:
    """The material of a painted line: a mark and a gap down its picture, whose middle half is painted."""
    name = f"side_line_{'yellow' if how.colour else 'white'}_{how.mark:g}_{how.gap:g}".replace(".", "p")
    if (known := f"{level.name}_{name}") in level.materials.get("art/road", {}):
        return known
    colour = _in_the_sun(Image.new("RGB", (16, 16), lane_marks.PAINT_YELLOW if how.colour else lane_marks.PAINT_WHITE))
    paint = np.zeros((256, 16), np.uint8)
    paint[:round(256 * how.mark / (how.mark + how.gap)), 4:12] = LINE_CLEAR
    return level.material("art/road", formats.material(
        known, level.picture(f"side_line_{'yellow' if how.colour else 'white'}", colour, "art/road"),
        opacity=level.picture(f"{name}_o", Image.fromarray(paint), "art/road", "data"), roughness=0.6)
        | formats.LAID | {"castShadows": False})


# -- where a player starts, and the sky ----------------------------------------------------

class Route:
    """The road's middle and its lanes, in the level's axes."""

    def __init__(self, c, sec, frame):
        self.s, self.xy, self.z, self.sec = c["s"], c["xy"] - (frame.e0, frame.n0), c["z"] - frame.h0, sec
        self.bridge, self.tunnel = c["bridge"], c["tunnel"]
        self.one_way = c.get("one_way", np.zeros(len(self.s), bool))
        ahead = np.column_stack([np.gradient(self.xy[:, 0]), np.gradient(self.xy[:, 1])])
        self.ahead = ahead / np.linalg.norm(ahead, axis=1, keepdims=True)

    def of(self, way: beamng_track.Way) -> Route:
        """The road a way is driven on: this one, or a race track's other layout's own."""
        if way.road is None:
            return self
        xy, no = way.road[:, :2], np.zeros(len(way.road), bool)
        return Route({"s": np.concatenate([[0], np.hypot(*np.diff(xy, axis=0).T).cumsum()]), "xy": xy, "z": way.road[:, 2], "bridge": no,
                      "tunnel": no}, {"half_left": way.road[:, 3], "half_right": way.road[:, 4]}, LocalFrame(0, 0, 0))

    def nearest(self, at) -> int:
        return int(np.hypot(*(self.xy - at[:2]).T).argmin())

    def lanes(self, at, reach_m: float, more_m: float = 0.0) -> shapely.Geometry:
        """Its lanes in plan for `reach_m` each way from the place nearest to `at`, `more_m` wider on both sides."""
        k = np.flatnonzero(np.abs(self.s - self.s[self.nearest(at)]) <= reach_m)
        if len(k) < 2:
            return shapely.Polygon()
        left = np.column_stack([-self.ahead[k, 1], self.ahead[k, 0]])
        edges = [self.xy[k] + side * left * (self.sec[half][k] + more_m)[:, None] for side, half in ((1, "half_left"), (-1, "half_right"))]
        a, b = edges
        quads = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
        return shapely.union_all(shapely.make_valid(quads))

    def at_station(self, station_m: float) -> int:
        return int(np.abs(self.s - station_m).argmin())

    def in_lane(self, i: int, back: bool) -> tuple[np.ndarray, np.ndarray]:
        """The middle of the left lane, a hand over the road, and which way it's driven."""
        d = -self.ahead[i] if back else self.ahead[i]
        half = min(self.sec["half_right" if back else "half_left"][i], WIDEST_HALF_M)
        return np.array([*(self.xy[i] + 0.45 * half * np.array([-d[1], d[0]])), self.z[i] + IN_LANE_UP_M]), d

    def by_kerb(self, station_m: float, back: bool, off_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Where something stands `off_m` from the road's left edge as it's driven, or in the middle of a narrower half, and the way
        it's driven there."""
        i = self.at_station(station_m)
        d = -self.ahead[i] if back else self.ahead[i]
        half = float(self.sec["half_right" if back else "half_left"][i])
        return np.array([*(self.xy[i] + max(half - off_m, half / 2) * np.array([-d[1], d[0]])), self.z[i]]), d

    def gate(self, name: str, i: int, back: bool, behind: float = 0.0) -> timed_runs.Gate:
        """A gate right across the road, and a place to stand in the lane `behind` metres before it."""
        lane, along = self.in_lane(i, back)
        half = float(self.sec["half_left"][i] + self.sec["half_right"][i]) / 2
        return timed_runs.Gate(name, np.array([*self.xy[i], self.z[i]]), along, half, lane - behind * np.array([*along, 0.0]))

    def on_road(self, at: np.ndarray) -> np.ndarray:
        """The same place, nearer the middle where a car's wheels would be over the road's edge."""
        i = self.nearest(at)
        out = at[:2] - self.xy[i]
        off, half = float(np.hypot(*out)), float(min(self.sec["half_left"][i], self.sec["half_right"][i]))
        most = max(half - CAR_M, half / 2)
        return at if off <= most else np.array([*(self.xy[i] + out * most / off), at[2]])

    def backwards(self, way: beamng_track.Way) -> bool:
        at, faces = way.start
        return bool(self.ahead[self.nearest(at)] @ faces[:2] < 0)


@dataclass
class OneRoad:
    """A road that's in the level, as its finished track left it. A level has one, or the few that are joined, each with the
    country that's nearest to it (`beamng_network`)."""
    work: WorkDir
    c: dict[str, np.ndarray]
    sec: dict
    scene: Scene
    far: Scene
    look: grass.Look
    key: str = ""  # what its own things' names end with, for every road but a level's first
    title: str = ""
    added: Scene | None = None  # what its track stage added
    extras: list[Scene] = field(default_factory=list)
    ways: list[beamng_track.Way] = field(default_factory=list)
    # The trees its own track leaves out: one whose trunk stands on the road, or that hides a sign, or in a farm's rows.
    no_trees: list[tuple[float, float]] = field(default_factory=list)
    tree_ground: Callable | None = None
    # From the road's middle to where another begins, by the side road that's now that other one: places and widths, a row each.
    leads: list[np.ndarray] = field(default_factory=list)
    # Which places (level axes) are its own to fill, and how far its ground there has been moved to meet the others'.
    holds: Callable[[np.ndarray], np.ndarray] = lambda at: np.ones(len(at), bool)
    moved: Callable[[np.ndarray], np.ndarray] = lambda at: np.zeros(len(at))

    @cached_property
    def route(self) -> Route:
        return Route(self.c, self.sec, self.scene.frame)

    @property
    def scenes(self) -> list[Scene]:
        return [s for s in (self.scene, self.far, self.added, *self.extras) if s is not None]

    @property
    def pits(self) -> bool:
        return any(m.name.startswith("1PITLANE") for m in self.scene.meshes)

    @classmethod
    def read(cls, work: WorkDir) -> OneRoad:
        """The road, its ground and its scenery."""
        centre = work.arrays(profile_stage.STAGE, "centreline.npz")
        c = {k: centre[k] for k in ("s", "xy", "z", "heading", "run", "bridge", "tunnel")}
        c["one_way"] = np.array([signals.is_one_way(run["tags"]) for run in work.read_json("01_route", "runs.json")])[c["run"]]
        scene, far = Scene.load(work.root / mesh_stage.STAGE), Scene.load(work.root / scenery_stage.STAGE)
        look = track_stage._grass_look(work)
        track_stage._match_far_ground([scene, far], look)
        return cls(work, c, work.arrays(section_stage.STAGE, "section.npz"), scene, far, look)

    def read_track(self, scratch: Path) -> dict:
        """What the track stage put on it, with the pictures in the folder `scratch`. Returns how much of some of it there is."""
        scratch.mkdir(parents=True, exist_ok=True)
        both, stats = [self.scene, self.far], {}
        self.tree_ground = track_stage._tree_ground(self.work, self.scene)
        self.added, self.ways = beamng_track.read(self.work, self.scene.frame, {m.name for s in both for m in s.meshes}, scratch,
                                                 track_stage.built_as_a_mirror(region_of(self.work), self.work))
        self.no_trees = [(d["x"], d["z"]) for d in track_stage._drop_colliders_on_road(both) if d["what"] == "tree"]
        self.no_trees += track_stage._trees_crowding_signs(self.work, both)
        farms = track_stage._FarmGround(self.work, self.c, self.scene)
        self.no_trees += farms.drop_orchard_trees(both)
        self.extras = [s for s in (farms.scene(self.sec, scratch, stats), farms.car_parks(scratch, stats),
                                   farms.sports_grounds(scratch, stats)) if s is not None]
        return stats

    def drawn(self) -> list[tuple[Scene, list]]:
        """Its scenes with the meshes to draw: the stretches that are damp apart, as the ordinary track's damp layout has them."""
        damp_doc, meshes = track_stage._damp(self.work), self.scene.meshes
        if damp_doc is not None:
            meshes, made = damp.split_road(meshes, damp_doc, self.c["s"], self.c["xy"], self.scene.frame)
            self.scene.materials |= {k: replace(m, texture=self.look.road(m.texture)) for k, m in made.items()}
        return [(self.scene, meshes), *((s, s.meshes) for s in self.scenes[1:])]


def _spawns(route: Route, title: str, ways: list[beamng_track.Way], pits: bool, key: str = "") -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(object, its words, position, heading) of each place to start, the first the one a player gets unasked: where the
    ordinary track's car waits for the start, each way it's driven, then the `pits` of a race track. A race track's other
    layouts go by their own names. A road that joins the first has a `key`."""
    def start(way: beamng_track.Way) -> tuple[np.ndarray, np.ndarray]:
        # The ordinary track's car waits at its side of a race's grid, or in the middle of the road on a lap of streets. Here
        # traffic comes the other way, and a narrow road's edge is close: it's in its lane.
        return way.start if pits else route.in_lane(route.nearest(way.start[0]), route.backwards(way))

    out = [(f"spawns{key or '_default'}", title, *start(ways[0]))]
    for way in ways[1:]:
        if way.key == "reverse":
            out.append((f"spawns_end{key}", f"{title}: {'the other way round' if way.closed else 'from the other end'}", *start(way)))
        else:
            out.append((f"spawns_{way.key}", way.title, *start(way)))
    return [*out, ("spawns_pits", f"{title}: the pits", *ways[0].pits)] if pits and not key else out


def _start_between(route: Route, title: str, closed: bool, others: list[np.ndarray], along: bool) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """One more place to start, as `_spawns` has them, away from the `others` at the road's ends: its highest point. A flat
    road, or one that climbs all the way, has the one halfway instead, unless it has some `along` it already."""
    top, taken = int(np.argmax(route.z)), [route.nearest(at) for at in others]
    off = np.abs(route.s[top] - route.s[taken])
    if closed:
        off = np.minimum(off, route.s[-1] - off)
    if off.min() >= TOP_OFF_M and route.z[top] - route.z[taken].max() >= TOP_OVER_M:
        return [("spawns_top", f"{title}: the highest point", *route.in_lane(top, False))]
    return [] if along else [("spawns_halfway", f"{title}: halfway {'round' if closed else 'along'}", *route.in_lane(route.at_station(route.s[-1] / 2), False))]


def _starts_on_the_way(r: OneRoad, mapped: Mapped) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """More places to start, as `_spawns` has them: every few kilometres along a road that isn't a race track, before the greatest named
    road that joins it round there."""
    s, taken, found, out = r.route.s, {r.title}, [], []
    guide = r.work.root / mesh_stage.STAGE / road_guide.FILE
    own = {name for row in json.loads(guide.read_text(encoding="utf-8"))["roads"] for name in row[1:]} if guide.exists() else set()
    many = 0 if r.pits else min(MOST_STARTS, round(s[-1] / START_EVERY_M) - 1)
    for way, whole in zip(mapped.drawn, mapped.ways) if many > 0 else ():
        if (name := next(filter(None, road_guide.named(way["tags"])), None)) and name not in own:
            for at in (p for p, node in zip(whole.line, whole.nodes) if node in mapped.of_route):
                i = r.route.nearest(at)
                if np.hypot(*(r.route.xy[i] - at)) < ON_ROUTE_M:
                    found.append((list(SIDE_ROADS).index(way["tags"]["highway"].removesuffix("_link")), float(s[i]), name))
    for k in range(1, many + 1):
        middle, half = s[-1] * k / (many + 1), s[-1] / (many + 1) / 2
        if near := [f for f in found if abs(f[1] - middle) < half and f[2] not in taken]:
            _, station, name = min(near, key=lambda f: (f[0], abs(f[1] - middle)))
            taken.add(name)
            out.append((f"spawns_at{r.key}_{k}", f"{r.title}: at {name}", *r.route.in_lane(r.route.at_station(max(station - START_BEFORE_M, 0)), False)))
    return out


def _gates(route: Route, way: beamng_track.Way) -> list[timed_runs.Gate]:
    """The gates of a timed run, in the order they're driven: a lap's line and its two sectors, or a road's start, a split time
    every few kilometres, and its finish. A race track's other layout has one more on its own road, where that's furthest from the
    main one's (`route`): its run can't be driven round the main one."""
    main, route = route, route.of(way)
    back = route.backwards(way)
    ends = {k: route.nearest(np.mean(v, axis=0)) for k, v in way.gates.items()}
    if way.closed:
        order = [("Start and finish", ends["line"]), *((f"Split {k}", ends[f"sector_{k}"]) for k in (1, 2) if f"sector_{k}" in ends)]
        if way.road is not None:
            order.append(("Its own road", int(cKDTree(main.xy).query(route.xy)[0].argmax())))
            order.sort(key=lambda gate: (gate[1] - ends["line"]) % len(route.s))
    else:
        a, b = route.s[ends["start"]], route.s[ends["finish"]]
        splits = min(MOST_SPLITS, max(1, round(abs(b - a) / SPLIT_EVERY_M) - 1))
        order = [("Start", ends["start"]), *((f"Split {k}", int(np.abs(route.s - (a + (b - a) * k / (splits + 1))).argmin()))
                                            for k in range(1, splits + 1)), ("Finish", ends["finish"])]
    return [route.gate(name, i, back, 0.0 if k else timed_runs.BEHIND_M) for k, (name, i) in enumerate(order)]


def _speed_cameras(level: Level, roads: list[OneRoad]) -> list[dict]:
    """The roads' real speed cameras, each on a pole at its left side, looking at the cars that come from both ways."""
    looks, poles = [], []
    guides = [(r, r.work.root / mesh_stage.STAGE / "road_guide.json") for r in roads]
    known_of = [(r.route, json.loads(guide.read_text(encoding="utf-8"))) for r, guide in guides if guide.exists()]
    for route, known, station, limit in ((route, known, *c) for route, known in known_of for c in known.get("cameras", ())):
        i, last = route.at_station(station), float(route.s[-1])
        posted = [r for r in known["limits"] if r[0] <= station]
        side = np.array([-route.ahead[i][1], route.ahead[i][0], 0.0])
        foot = np.array([*route.xy[i], route.z[i]]) + side * (route.sec["half_left"][i] + POLE_OFF_M)
        for back in (False, True):
            here = limit or (posted[-1][2 if back else 1] if posted else 0)
            at = station + (freeroam.BEFORE_M if back else -freeroam.BEFORE_M)
            if not here or not 0 < at < last:
                continue
            k = route.at_station(at)
            looks.append(freeroam.Camera(foot, foot + (0, 0, POLE_M), np.array([*route.xy[k], route.z[k]]), -route.ahead[k] if back else route.ahead[k],
                                         float(route.sec["half_left"][k] + route.sec["half_right"][k]) + 2, here))
            poles.append(((id(route), station), foot, route.ahead[i]))
    if not looks:
        return []
    folder, grey = "art/shapes/speed_camera", Image.new("RGB", (16, 16), POLE_COLOUR)
    material = level.material(folder, formats.material(f"{level.name}_speed_camera", level.picture("speed_camera", grey, folder), roughness=0.5, ground="METAL"))
    level.put(f"{folder}/speed_camera.dae", formats.dae([(1, [formats.boxes(material, POLE)])]))
    seen = {which: (foot, ahead) for which, foot, ahead in poles}
    return freeroam.cameras(looks) + [
        {"class": "TSStatic", "name": f"speed_camera_pole_{k + 1}", "shapeName": level.path(f"{folder}/speed_camera.dae"),
         "position": formats.rounded(foot), "rotationMatrix": formats.turned(float(np.degrees(np.arctan2(ahead[1], ahead[0]))) - 90),
         "scale": [1, 1, 1], "collisionType": "Visible Mesh Final", "decalType": "None"} for k, (foot, ahead) in enumerate(seen.values())]


def _petrol_stations(level: Level, pumps: list[tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    """Every petrol pump the track has, as one that fills a car."""
    if not pumps:
        return []
    near = cKDTree([at[:2] for at, _ in pumps]).query_pairs(ONE_STATION_M, output_type="ndarray")
    count, which = connected_components(coo_matrix((np.ones(len(near)), near.T), shape=(len(pumps),) * 2), directed=False)
    objects, listed = freeroam.stations([[p for p, w in zip(pumps, which) if w == k] for k in range(count)])
    level.put(freeroam.STATIONS_FILE, formats.as_json(listed, indent=1))
    return objects


def _bays(roads: list[OneRoad], land: Land) -> list[dict]:
    """The empty bays of the car parks along the roads, for the game's own parked cars."""
    grid, frame, places, ways = land.grid, roads[0].scene.frame, [], []
    for r in roads:
        path = r.work.root / scenery_stage.STAGE / scenery_stage.CAR_PARKS
        if not path.exists():
            continue
        plan = np.load(path)
        xy = plan["xy"] - (frame.e0, frame.n0)
        free = (plan["car"] < 0) & (np.abs(xy - (grid.x0 + grid.side / 2, grid.y0 + grid.side / 2)).max(axis=1) < grid.side / 2 - 8) & r.holds(xy)
        places.append(np.column_stack([xy, grid.height(land.top, xy)])[free])
        ways.append(plan["into"][free])
    return freeroam.bays(np.concatenate(places), np.concatenate(ways)) if places else []


def _seen(pictures: beamng_pictures.Pictures, route: Route, way: beamng_track.Way) -> dict[str, bytes]:
    """The pictures of what's driven one way along a road."""
    road = route.of(way)
    if way.closed:
        return pictures.run(np.concatenate([road.xy, road.xy[:1]]), way.gates["line"].mean(axis=0))
    return pictures.run(road.xy, way.start[0], way.gates["finish"].mean(axis=0))


def _timed_runs(level: Level, route: Route, title: str, ways: list[beamng_track.Way], pictures: beamng_pictures.Pictures) -> int:
    """A run against the clock for each way the road is driven. Returns how many."""
    when = int(time.time())
    for way in ways:
        road = route.of(way)
        gates, laps = _gates(route, way), 0
        name = way.title or title
        length = float(road.s[-1]) if way.closed else float(abs(road.s[road.nearest(gates[-1].at)] - road.s[road.nearest(gates[0].at)]))
        splits = sum(g.name.startswith("Split") for g in gates)
        times = f"{splits} split time{'s' * (splits != 1)}"
        if way.closed:
            laps = 3 if length < 4000 else 2
            words = f"{laps} laps of {length / 1000:.1f} km against the clock, with {times} a lap."
        else:
            words = f"{length / 1000:.1f} km against the clock, from one end to the other, with {times}."
        folder = f"gameplay/missions/{level.name}/{timed_runs.KIND}/{way.key}"
        level.beside(f"{folder}/info.json", formats.as_json(timed_runs.info(level.name, way.key, name, words, gates[0], way.seconds, laps, when=when),
                                                      indent=1))
        level.beside(f"{folder}/race.race.json", formats.as_json(timed_runs.race(gates, name, laps, when), indent=1))
        for file, data in _seen(pictures, route, way).items():
            level.beside(f"{folder}/{file}", data)
    return len(ways)


def _rally_stages(level: Level, route: Route, title: str, ways: list[beamng_track.Way], pictures: beamng_pictures.Pictures) -> int:
    """A rally stage with a co-driver's notes for each way a road is driven, but for a circuit or a short road. Returns how many."""
    made, when = 0, int(time.time())
    at = np.column_stack([route.xy, route.z])
    for way in (w for w in ways if not w.closed):
        gates, onward = _gates(route, way), -1 if route.backwards(way) else 1
        stations = [onward * float(route.s[route.nearest(g.at)]) for g in gates]
        first, last = sorted(onward * route.s[[0, -1]])
        # Its cars stop some way past its finish: where the road ends too soon for that, the finish comes earlier.
        finish = min(stations[-1], last - rally.LAST_M - rally.AFTER_M)
        length = finish - stations[0]
        if length < rally.LEAST_M:
            continue
        gates = [g for g, s in zip(gates[:-1], stations) if s < finish - 100] + [route.gate("Finish", route.at_station(onward * finish), onward < 0)]
        road = rally.road(route.s, at, route.sec["unsealed"], route.bridge, route.tunnel, onward * stations[0],
                          onward * (finish + rally.AFTER_M + rally.LAST_M), min(rally.BEFORE_M, stations[0] - first))
        words = f"{length / 1000:.1f} km with a co-driver. Stop at the stop control, {rally.AFTER_M:.0f} m past the finish."
        files = rally.stage(road, gates, length, level.name, way.key, f"{way.title or title}: rally stage", words,
                            way.seconds * length / max(stations[-1] - stations[0], 1.0), when)
        folder = f"gameplay/missions/{level.name}/{rally.KIND}/{way.key}"
        for file, doc in files.items():
            level.beside(f"{folder}/{file}", formats.as_json(doc, indent=1))
        for file, data in _seen(pictures, route, way).items():
            level.beside(f"{folder}/{file}", data)
        made += 1
    return made


def _street_lights(level: Level, lamps: list[beamng_track.Lamp]) -> list[dict]:
    """Each street light's lens, and the light under it. The game turns the light on at dusk and off at dawn (`nightLight`), and
    the lens of the object that names it as its `child` glows in its colour."""
    if not lamps:
        return []
    out, folder = [], "art/shapes/lamps"
    material = level.material(folder, formats.lamp_material(f"{level.name}_lamp", LENS_COLOUR, LENS_NITS))
    for i, lamp in enumerate(lamps):
        shape = f"{folder}/lens_{lamp.kind.key}.dae"
        if shape not in level.files:
            corners = lamp.lens.reshape(-1, 3)
            faces = np.repeat(np.cross(lamp.lens[:, 1] - lamp.lens[:, 0], lamp.lens[:, 2] - lamp.lens[:, 0]), 3, axis=0)
            level.put(shape, formats.dae([(1, [formats.Part(material, corners, faces / np.maximum(np.linalg.norm(faces, axis=1, keepdims=True), 1e-9),
                                                            corners[:, :2], np.arange(len(corners)).reshape(-1, 3))])]))
        colour = [*(float(c) for c in lamp.kind.colour.split(",")[:3]), 1]
        out += [{"class": "TSStatic", "name": f"lamp_{i}", "shapeName": level.path(shape), "position": formats.rounded(lamp.at),
                 "rotationMatrix": formats.turned(lamp.degrees), "scale": [1, 1, 1], "collisionType": "None", "decalType": "None",
                 "child": f"street_light_{i}", "useInstanceRenderData": True, "instanceColor": [0, 0, 0, 1]},
                {"class": "SpotLight", "name": f"street_light_{i}", "position": formats.rounded(lamp.at - (0, 0, 0.15)),
                 "rotationMatrix": formats.DOWN, "nightLight": "1", "isEnabled": False, "brightness": 1, "intensityUnit": "cd",
                 "intensity": LAMP_CD[lamp.kind.key], "color": colour, "range": lamp.kind.range_m, "innerAngle": LAMP_DEG[0],
                 "outerAngle": LAMP_DEG[1], "castShadows": False}]
    return out


def _races(level: Level, route: Route, title: str, ways: list[beamng_track.Way], pictures: beamng_pictures.Pictures) -> int:
    """A race against the computer's cars for each way the road is driven, from the ordinary track's grid. Returns how many. A race
    track's other layout has none if it takes part of the main lap the other way: the game's cars know that as a one-way road."""
    made, when = 0, int(time.time())
    for way in (w for w in ways if len(w.grid) > 1):
        road = route.of(way)
        if way.road is not None and _against(shapely.LineString(route.xy), road.xy):
            continue
        back = road.backwards(way)
        onward, whole = -1 if back else 1, float(road.s[-1])
        start = float(road.s[road.nearest(way.gates["line" if way.closed else "start"].mean(axis=0))])
        length = whole if way.closed else abs(float(road.s[road.nearest(way.gates["finish"].mean(axis=0))]) - start)
        stretches = int(np.clip(round(length / races.GATE_EVERY_M), 3, races.MOST_GATES))
        along = length * np.arange(stretches + (not way.closed)) / stretches
        if way.road is not None:  # the computer's cars go the shortest way from gate to gate, so there's one on each stretch of its own
            along = _on_each(along, [((a - start) % whole, (b - start) % whole) for a, b in _apart(road, route)])
        at = start + onward * along
        where = [road.at_station(s) for s in (at % whole if way.closed else at)]
        gates = [road.gate(f"Gate {k + 1}", i, back, 0.0 if k else timed_runs.BEHIND_M) for k, i in enumerate(where)]
        laps = 0 if not way.closed else 5 if length < 2000 else 3
        words = f"Against up to {min(len(way.grid) - 1, races.MOST_CARS)} computer cars like yours, " + (
            f"over {laps} laps of {length / 1000:.1f} km." if laps else f"{length / 1000:.1f} km from one end to the other.")
        mark = road.gate("Mark", road.at_station((start + onward * MARK_M) % whole), back)
        files = races.files(gates, [(road.on_road(at), faces) for at, faces in way.grid], mark, level.name, way.key, f"{way.title or title}: race", words, way.seconds, laps, when)
        folder = f"gameplay/missions/{level.name}/{races.KIND}/{way.key}"
        for file, doc in files.items():
            level.beside(f"{folder}/{file}", formats.as_json(doc, indent=1))
        for file, data in _seen(pictures, route, way).items():
            level.beside(f"{folder}/{file}", data)
        made += 1
    return made


def _chases(level: Level, route: Route, title: str, ways: list[beamng_track.Way], pictures: beamng_pictures.Pictures) -> int:
    """A police chase for each way a road is driven, but for a circuit or a short road. Returns how many."""
    made, when = 0, int(time.time())
    for way in (w for w in ways if not w.closed):
        back = route.backwards(way)
        onward = -1 if back else 1
        start, finish = (float(route.s[route.nearest(way.gates[k].mean(axis=0))]) for k in ("start", "finish"))
        length = abs(finish - start) - escape.AHEAD_M
        if length < escape.LEAST_M:
            continue

        def gate(name: str, on_m: float, behind_m: float = 0.0) -> timed_runs.Gate:
            return route.gate(name, route.at_station(start + onward * on_m), back, behind_m)

        first, last = gate("Start", escape.AHEAD_M, timed_runs.BEHIND_M), route.gate("Finish", route.at_station(finish), back)
        police = [gate(f"Police {k + 1}", escape.AHEAD_M - escape.FIRST_M - k * escape.APART_M) for k in range(escape.POLICE)]
        words = f"{length / 1000:.1f} km with {escape.POLICE} police cars behind you. Get to the other end, and stop there."
        files = escape.files(first, police, last, gate("Mark", CHASE_MARK_M), [first, last], level.name, way.key,
                             f"{way.title or title}: police chase", words, way.seconds * length / (length + escape.AHEAD_M), when)
        folder = f"gameplay/missions/{level.name}/{escape.KIND}/{way.key}"
        for file, doc in files.items():
            level.beside(f"{folder}/{file}", formats.as_json(doc, indent=1))
        for file, data in _seen(pictures, route, way).items():
            level.beside(f"{folder}/{file}", data)
        made += 1
    return made


def _runaways(level: Level, route: Route, title: str, ways: list[beamng_track.Way], pictures: beamng_pictures.Pictures) -> int:
    """A runaway to stop for each way a road is driven, but for a circuit or a short road. Returns how many."""
    made, when = 0, int(time.time())
    for way in (w for w in ways if not w.closed):
        back = route.backwards(way)
        start, finish = (float(route.s[route.nearest(way.gates[k].mean(axis=0))]) for k in ("start", "finish"))
        length = abs(finish - start)
        if length < runaway.LEAST_M:
            continue

        def gate(name: str, on_m: float, behind_m: float = 0.0) -> timed_runs.Gate:
            return route.gate(name, route.at_station(start + (-on_m if back else on_m)), back, behind_m)

        words = (f"You're the police. Stop the car ahead of you before it gets to the other end, {length / 1000:.1f} km away: block it, spin it round "
                 "or run it off the road, and stand beside it for five seconds.")
        about = runaway.info(gate("Start", 0, timed_runs.BEHIND_M), gate("Runaway", runaway.AHEAD_M), route.gate("Finish", route.at_station(finish), back),
                             gate("Mark", RUNAWAY_MARK_M), level.name, way.key, f"{way.title or title}: stop the runaway", words, way.seconds, when, level.mirrored)
        folder = f"gameplay/missions/{level.name}/{runaway.KIND}/{way.key}"
        level.beside(f"{folder}/info.json", formats.as_json(about, indent=1))
        for file, data in _seen(pictures, route, way).items():
            level.beside(f"{folder}/{file}", data)
        made += 1
    return made


def _deliveries(level: Level, route: Route, title: str, ways: list[beamng_track.Way], pictures: beamng_pictures.Pictures,
                pumps: list[tuple[np.ndarray, np.ndarray]]) -> int:
    """A load to take along the road for each way it's driven, but for a circuit or a short road: fuel for the furthest petrol station on it,
    or goods for the other end. Returns how many."""
    made, when = 0, int(time.time())
    for way in (w for w in ways if not w.closed):
        back = route.backwards(way)
        order = np.arange(len(route.s))[::-1] if back else np.arange(len(route.s))
        first, last = (route.nearest(way.gates[k].mean(axis=0)) for k in ("start", "finish"))
        on = order[(order <= first) & (order >= last)] if back else order[(order >= first) & (order <= last)]
        if len(on) < 2:
            continue
        s, xy, z = np.abs(route.s[on] - route.s[on[0]]), route.xy[on], route.z[on]
        if s[-1] < deliveries.LEAST_M:
            continue
        wide, one_way = (route.sec["half_left"] + route.sec["half_right"])[on], route.one_way[on]
        by = [(int(off.argmin()), off.min()) for off in (np.hypot(*(xy - at[:2]).T) for at, _ in pumps)]
        end = max((k for k, off in by if s[k] > deliveries.LEAST_M and off < STATION_BY_M), default=None)
        rig = deliveries.rig_for(s[:end + 1], xy[:end + 1], z[:end + 1], wide[:end + 1], one_way[:end + 1], True) if end is not None else None
        if (fuel := rig is not None) is False:
            end, rig = len(on) - 1, deliveries.rig_for(s, xy, z, wide, one_way, False)
        begin = deliveries.start(s, xy, z, rig.long_m)
        behind = np.flatnonzero(s >= s[begin] - rig.long_m)[0]
        along = np.array([*(xy[begin] - xy[behind]), z[begin] - z[behind]])
        at = route.in_lane(on[begin], back)[0] - (0, 0, IN_LANE_UP_M)
        goal = route.gate("Goal", on[end], back)
        km = (s[end] - s[begin]) / 1000
        words = f"Take {rig.says} to {'the petrol station' if fuel else 'the other end of the road'}, {km:.1f} km away."
        mark = route.gate("Mark", on[np.searchsorted(s, DELIVERY_MARK_M)], back)
        takes = deliveries.seconds(s[begin:end + 1], xy[begin:end + 1], z[begin:end + 1], rig)
        about = deliveries.info(level.name, way.key, f"{way.title or title}: {'fuel for the petrol station' if fuel else 'a delivery'}", words, mark,
                                goal.at, max(goal.half + 2, deliveries.within(s[:end + 1], xy[:end + 1], rig)), takes, when)
        folder = f"gameplay/missions/{level.name}/{deliveries.KIND}/{way.key}"
        level.beside(f"{folder}/info.json", formats.as_json(about, indent=1))
        level.beside(f"{folder}/{deliveries.VEHICLES}", formats.lines(deliveries.vehicles(rig, at, along, level.mirrored)))
        for file, data in _seen(pictures, route, way).items():
            level.beside(f"{folder}/{file}", data)
        made += 1
    return made


def _road_names(level: Level, roads: list[OneRoad], drivable: list[dict], mapped: Mapped, mph: bool) -> None:
    """The names and limits of the routes and the side roads round them, and the app that shows them."""
    found = []
    for r in roads:
        guide = r.work.root / mesh_stage.STAGE / road_guide.FILE
        known = json.loads(guide.read_text(encoding="utf-8")) if guide.exists() else {"roads": [], "limits": []}
        s, line = r.route.s, np.column_stack([r.route.xy, r.route.z])
        cuts = sorted({0.0, *(row[0] for row in (*known["roads"], *known["limits"]) if row[0] < s[-1])})
        for a, b in zip(cuts, [*cuts[1:], float(s[-1])]):
            i, j = r.route.at_station(a), r.route.at_station(b)
            if j <= i:
                continue
            name, number = next((row[1:] for row in reversed(known["roads"]) if row[0] <= a), ("", ""))
            ahead, back = next((row[1:] for row in reversed(known["limits"]) if row[0] <= a), (0, 0))
            wide = float((r.sec["half_left"] + r.sec["half_right"])[i:j + 1].max())
            found.append(road_app.Road(name, number, line[i:j + 1], wide, ahead or 0, back or 0))
    tags = {str(way.get("key", way["id"])): way["tags"] for way in mapped.drawn}
    for o in drivable:
        if (way := re.fullmatch(r"road_(\d+)_\d+", o["name"])) and way[1] in tags:
            nodes, limit = np.array(o["nodes"]), _limit(tags[way[1]], mph)
            found.append(road_app.Road(*road_guide.named(tags[way[1]]), nodes[:, :3], float(nodes[0, 3]), limit, limit))
    level.put(road_app.FILE, road_app.names(found, mph))
    for path, data in road_app.app().items():
        formats.write(level.root.parent.parent / path, data)  # as it is, in a country that drives on the right too
        level.others.add(path)


def _bus_routes(level: Level, roads: list[OneRoad], pictures: beamng_pictures.Pictures) -> tuple[list[dict], int]:
    """A bus route each way along a road that has stops enough, by their real names. Returns the stops, and how many routes."""
    lines = []
    for r in roads:
        built, mapped = (r.work.root / stage / "bus_stops.json" for stage in (mesh_stage.STAGE, "01_route"))
        if not built.exists() or not mapped.exists():
            continue
        called = {m["node"]: m.get("name") for m in json.loads(mapped.read_text(encoding="utf-8"))["stops"]}
        drawn = json.loads(built.read_text(encoding="utf-8"))["drawn"]
        one_way = r.route.one_way
        route, number = r.route, len({line.number for line in lines}) + 1
        last = float(route.s[-1])
        for back, side in ((False, "L"), (True, "R")):
            here = sorted((d for d in drawn if d["side"] == side and bus_routes.END_M < d["station_m"] < last - bus_routes.END_M),
                          key=lambda d: d["station_m"], reverse=back)
            here = [here[i] for i in bus_routes.picked([d["station_m"] for d in here])]
            if not here or back and one_way[(route.s >= here[-1]["station_m"]) & (route.s <= here[0]["station_m"] + bus_routes.START_M)].any():
                continue
            onward, stops = -1 if back else 1, []
            for k, d in enumerate(here):
                at, along = route.by_kerb(d["station_m"] - onward * bus_routes.BEHIND_M, back, bus_routes.KERB_M)
                stops.append(bus_routes.Stop(called.get(d["node"]) or f"Stop {k + 1}", at, along))
            first = here[0]["station_m"] - onward * (bus_routes.BEHIND_M + bus_routes.START_M)
            lines.append(bus_routes.Line(r.title, number, back, stops, *route.by_kerb(np.clip(first, BUS_M, last - BUS_M), back, bus_routes.KERB_M)))
    if not lines:
        return [], 0
    level.put(bus_routes.FILE, formats.as_json(bus_routes.routes(lines), indent=1))
    level.put(bus_routes.TEMPLATE, formats.as_json(bus_routes.template(), indent=1))
    level.put(bus_routes.PICTURE, pictures.run(np.concatenate([[s.at for s in line.stops] for line in lines]))["preview.jpg"])
    return bus_routes.stops(lines), len(lines)


def _drift_zones(level: Level, roads: list[OneRoad], pictures: beamng_pictures.Pictures) -> tuple[list[dict], int]:
    """The files of each road's drift zones, and the lines of paint across the road at their ends. Returns how many there are too."""
    found = [(r, k + 1, a, b) for r in roads for k, (a, b) in enumerate(drift_zones.find(r.route.s, r.c["heading"]))]
    if not found:
        return [], 0
    shapes, painted = "art/shapes/drift_zones", []
    colour, opacity = (level.picture(f"drift_line{end}", im, shapes, kind) for end, im, kind in zip(("", "_o"), _spray(), ("color", "data")))
    paint = level.material(shapes, formats.material(f"{level.name}_drift_line", colour, opacity=opacity, blend=True))
    tops = {r.key: _road_top(r.scene) for r in roads if any(r is one for one, *_ in found)}
    for r, k, a, b in found:
        route, key = r.route, f"drift_zone_{k}{r.key}"
        at = np.linspace(a, b, max(round((b - a) / drift_zones.GATE_EVERY_M), 2) + 1)
        gates = [route.gate(f"Gate {i + 1}", route.at_station(s), False) for i, s in enumerate(at)]
        marks = []
        for gate, end in ((gates[0], "one"), (gates[-1], "two")):
            called = f"{key}_line_{end}"
            marks.append([called])
            level.put(f"{shapes}/{called}.dae", formats.dae([(1, [_two_lines(gate, tops[r.key], paint)])]))
            painted.append({"class": "TSStatic", "name": called, "shapeName": level.path(f"{shapes}/{called}.dae"),
                            "position": formats.rounded(gate.at), "rotationMatrix": formats.turned(0), "scale": [1, 1, 1],
                            "collisionType": "None", "decalType": "None"})
        whole = (route.s >= a - drift_zones.PAST_M) & (route.s <= b + drift_zones.PAST_M)
        files = drift_zones.files(f"{r.title}: drift zone {k}", gates, route.gate("Approach", route.at_station(a - drift_zones.APPROACH_M), False),
                                  np.column_stack([route.xy, route.z])[whole], marks, level.path(f"{drift_zones.FOLDER}/{key}"))
        for file, doc in files.items():
            level.put(f"{drift_zones.FOLDER}/{key}/{file}", formats.as_json(doc, indent=1))
        level.put(f"{drift_zones.FOLDER}/{key}/preview.jpg", pictures.run(route.xy[(route.s >= a) & (route.s <= b)], gates[0].at, gates[-1].at)["preview.jpg"])
    return painted, len(found)


def _road_top(scene: Scene, called: re.Pattern = ROAD_MESH) -> Callable:
    """How high a track's road is at points in the level's plan, NaN where there's none."""
    tri = [np.asarray(m.positions, float)[m.triangles] for m in scene.meshes if called.match(m.name) and len(m.triangles)]
    cover = validate._Cover(np.concatenate([np.zeros((0, 3, 3)), *tri]))
    return lambda xy: cover.top(np.asarray(xy)[:, :2] * (1, -1))


def _two_lines(gate: timed_runs.Gate, top: Callable, paint: str) -> formats.Part:
    """Two lines right across the road, a little over it. A line drawn as a road of the game's own doesn't show on a shape."""
    half, along = gate.half - PAINT_OFF_M, np.asarray(gate.along[:2])
    across = np.array([-along[1], along[0]])
    at = np.linspace(-half, half, max(int(np.ceil(2 * half / LINE_PIECE_M)), 2) + 1)
    pos, uv, tri = [], [], []
    for aside in (-DRIFT_LINES_M / 2, DRIFT_LINES_M / 2):
        for v, edge in ((0.0, aside + DRIFT_LINE_M / 2), (1.0, aside - DRIFT_LINE_M / 2)):
            xy = gate.at[:2] + edge * along + np.outer(at, across)
            z = top(xy)
            pos.append(np.column_stack([xy, np.where(np.isfinite(z), z, gate.at[2]) + LINE_UP_M]) - gate.at)
            uv.append(np.column_stack([at / LINE_PICTURE_M, np.full(len(at), v)]))
        a = np.arange(len(at) - 1) + (len(pos) - 2) * len(at)
        b = a + len(at)
        tri += [np.column_stack([a, a + 1, b]), np.column_stack([a + 1, b + 1, b])]
    pos = np.concatenate(pos)
    return formats.Part(paint, pos, np.tile([0.0, 0.0, 1.0], (len(pos), 1)), np.concatenate(uv), np.concatenate(tri))


def _spray() -> tuple[Image.Image, Image.Image]:
    """A line of orange spray paint: its colour, and how much of it there is, along the picture and thin at both sides."""
    rng = np.random.default_rng(7)
    across = np.abs(np.linspace(-1, 1, 32))[:, None]
    thick = np.clip(1.6 * (1 - across**2), 0, 1) * (0.75 + 0.25 * ndimage.gaussian_filter(rng.random((32, 256)), 3, mode="wrap") * 2)
    return Image.new("RGB", (256, 32), DRIFT_COLOUR), Image.fromarray((np.clip(thick * (rng.random((32, 256)) < 0.35 + thick), 0, 1) * 235).astype(np.uint8))


def _apart(road: Route, main: Route) -> list[tuple[float, float]]:
    """Where a layout's own road, which runs the way it's driven, isn't the main lap's: from and to, m along it."""
    apart = shapely.distance(shapely.LineString(main.xy).simplify(0.05), shapely.points(road.xy[:-1])) > LAYOUT_APART_M
    if apart.all() or not apart.any():
        return []
    first = int(np.flatnonzero(~apart)[0])
    edge = np.flatnonzero(np.diff(np.concatenate([np.roll(apart, -first), [False]]).astype(int))).reshape(-1, 2)
    return [(float(road.s[(a + first) % len(apart)]), float(road.s[(b + first) % len(apart)])) for a, b in edge if b - a >= LAYOUT_LEAST_M]


def _against(line: shapely.LineString, xy: np.ndarray) -> bool:
    """Whether a lap, a place a metre, takes a stretch of a line the other way."""
    on = xy[shapely.distance(line, shapely.points(xy)) < LAYOUT_APART_M]
    return int((np.diff(shapely.line_locate_point(line, shapely.points(on))) < 0).sum()) >= LAYOUT_LEAST_M


def _on_each(along: np.ndarray, stretches: list[tuple[float, float]]) -> np.ndarray:
    """The gates' places (m after the start), with one more in the middle of each stretch that has none. The start's own has it."""
    for a, b in stretches:
        if a < b and not ((along > a) & (along < b)).any():
            along = np.sort(np.append(along, (a + b) / 2))
    return along


def _on_the_roads(junctions: list[traffic_lights.Junction], roads: list[dict]) -> list[traffic_lights.Junction]:
    """The same junctions, with their stop lines where the game's traffic drives. On a one-way street that's the middle of its
    road: a car that stops with its nose over the line goes on through the red unless it's within its own length of that place,
    sideways too. A side road's is on that road: one that bends before the junction isn't where its last few metres point."""
    streets = [shapely.LineString(np.array(r["nodes"])[:, :2]) for r in roads if r["name"].startswith("route") and r["oneWay"]]
    for way in (w for j in junctions for w in j.ways_in if not w.side):
        here = shapely.Point(way.stop[:2])
        line = min(streets, key=here.distance, default=None)
        if line is not None and line.distance(here) < STOP_OFF_M:
            way.stop = np.array([*line.interpolate(line.project(here)).coords[0], way.stop[2]])
    lines = [(r, shapely.LineString(np.array(r["nodes"])[:, :2])) for r in roads if not r["name"].startswith("route")]
    for way in (w for j in junctions for w in j.ways_in if w.side):
        here, near = shapely.Point(way.stop[:2]), []
        for r, line in lines:
            at = line.project(here)
            a, b = (np.array(line.interpolate(v).coords[0]) for v in (max(at - 1, 0), min(at + 1, line.length)))
            along = (b - a) / np.linalg.norm(b - a)
            if (off := line.distance(here)) < STOP_OFF_M and abs(along @ way.along) > 0.5 and not (r["oneWay"] and along @ way.along < 0):
                near.append((off, np.array(line.interpolate(at).coords[0]), along * np.sign(along @ way.along), r["oneWay"]))
        if near:
            _, at, along, one_way = min(near, key=lambda n: n[0])
            aside = 0.0 if one_way else beamng_track.SIDE_LANE_M
            way.stop, way.along = np.array([*(at + aside * np.array([-along[1], along[0]])), way.stop[2]]), along
    return junctions


def _traffic_lights(level: Level, junctions: list[traffic_lights.Junction]) -> list[dict]:
    """Traffic lights that change, and that the game's traffic obeys: the level's two files of them, and the lenses that they
    light, one object for each set at a junction."""
    if not junctions:
        return []
    made, walkers = traffic_lights.files(junctions)
    out, folder = [], "art/shapes/traffic_lights"
    for kind, colours in traffic_lights.LENSES.items():
        lit, palette = traffic_lights.pictures(kind)
        name = f"{level.name}_{'cars' if kind == traffic_lights.CARS else 'walkers'}"
        material = level.material(folder, formats.signal_material(
            name, level.picture(f"{name}_lit", lit, folder), level.picture(f"{name}_palette", palette, folder), LENS_NITS))
        for j, group in itertools.product(junctions, traffic_lights.GROUPS):
            lenses = {k: j.lenses[group, k] for k in colours if (group, k) in j.lenses}
            if not lenses:
                continue
            tri = np.concatenate([t[..., :3] for t in lenses.values()])
            uv = np.concatenate([traffic_lights.uv(kind, k, t[..., 3:].reshape(-1, 2)) for k, t in lenses.items()])
            faces = np.repeat(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), 3, axis=0)
            faces /= np.maximum(np.linalg.norm(faces, axis=1, keepdims=True), 1e-9)
            called = traffic_lights.controller(j, group, kind)
            level.put(f"{folder}/{called}.dae", formats.dae([(1, [formats.Part(
                material, tri.reshape(-1, 3) - j.at, faces, uv, np.arange(3 * len(tri)).reshape(-1, 3))])]))
            out.append({"class": "TSStatic", "name": f"lenses_{called}", "shapeName": level.path(f"{folder}/{called}.dae"),
                        "position": formats.rounded(j.at), "rotationMatrix": formats.turned(0), "scale": [1, 1, 1],
                        "collisionType": "None", "decalType": "None", "dynamic": True,
                        "signalInstance": traffic_lights.instance(j, group, kind), "useInstanceRenderData": True,
                        **{k: [0, 0, 0, 1] for k in formats.INSTANCE_COLOURS}})
    level.put(traffic_lights.FILE, formats.as_json(made, indent=1))
    level.put(traffic_lights.DEFINITIONS_FILE, formats.as_json(walkers, indent=1))
    return out


def _date(at: seasons.Look) -> dict[str, int]:
    return {"year": at.day.year, "month": at.day.month, "day": at.day.day}


def _sky(lat: float, lon: float, at: seasons.Look) -> list[dict]:
    """A clear morning. Without `enableStartTimeFallBack` turned off, the game takes a quarter of a day off the start time."""
    return [{"class": "TimeOfDay", "name": "tod", "version": 2, "enableStartTimeFallBack": False, "play": False, "axisTilt": 23.44, "latitude": round(lat, 4), "longitude": round(lon, 4), **_date(at),
             "startTime": seasons.STARTS[at.season], "time": seasons.STARTS[at.season], "celestialProfile": "earth"},
            {"class": "LevelInfo", "name": "theLevelInfo", "fogDensity": 0.0004, "fogAtmosphereHeight": 800, "visibleDistance": 30000,
             "nearClip": 0.1, "gravity": -9.80665, "globalEnviromentMap": "BNG_Sky_02_cubemap",  # the game's own spelling, and sky
             "bigMapTimeOfDay": 0.1,  # early afternoon, whenever a player opens the map: at night it would be dark
             **({"temperatureCurveC": SNOW_DAY_C} if at.snowfall else {})},
            {"class": "ScatterSky", "name": "sunsky"},
            # A few clouds, drawn with the game's own picture, and rain for a player who turns it on: the level has none falling.
            # It snows instead on a road among snow, as the game's slider for rain moves the first of these it finds.
            {"class": "CloudLayer", "name": "clouds", "texture": "art/skies/clouds/clouds_normal_displacement.png", "coverage": 0.8 if at.snowfall else 0.35,
             "baseColor": [0.99, 0.99, 0.99, 0.4], "exposure": 1.45, "windSpeed": 0.1, "altitudeKm": 1.4, "Textures": [
                 {"texDirection": [1, 0.5], "texScale": 0.4, "texSpeed": 0.001}, {"texDirection": [1, 0.3], "texScale": 1.5, "texSpeed": 0.002},
                 {"texDirection": [0.8, 1], "texScale": 4, "texSpeed": 0.002}]},
            {"class": "Precipitation", "numDrops": 0, "minMass": 4, "maxMass": 5, "useWind": True, "fadeDist": 5, "fadeDistEnd": 10} | (
                {"name": "snow", "dataBlock": "Snow_menu", "boxWidth": 16, "boxHeight": 10, "dropSize": 1, "minSpeed": 0.1, "maxSpeed": 0.2,
                 "useTurbulence": True} if at.snowfall else
                {"name": "rain", "dataBlock": "rain_medium", "boxWidth": 14, "boxHeight": 8, "dropSize": 0.5, "minSpeed": 0.4, "maxSpeed": 0.5,
                 "splashSize": 0.25, "splashMS": 80, "useTurbulence": False}),
            # A light breeze, for the trees: about the middle of what the game's own levels have.
            {"class": "ForestWindEmitter", "name": "breeze", "position": [0, 0, 0], "strength": 0.5, "gustYawFrequency": 0.1,
             "hasMount": False}]


# -- the level -----------------------------------------------------------------------------

def _notes(work: WorkDir, title: str, credits: Sequence = (), mixes: Sequence[str] = (), named: bool = False) -> str:
    """The track's own sources and estimates, without what's only so in the other game. `credits`: what more the level is made
    from. `mixes`: the kinds of thing that it adds to the track's combined data (`core.combined`).
    `named`: whether it has a list of the roads' names (`core.beamng.road_app`)."""
    text = next((work.root / track_stage.STAGE).glob("*/ATTRIBUTION.txt")).read_text(encoding="utf-8")
    text = re.sub(rf"^{re.escape(road_guide.FILE)} holds .*\n.*\n", "", text, flags=re.MULTILINE)  # it's for the other game's app
    kept = [ln for ln in text.splitlines()[1:] if not any(w in ln for w in ("CSP", "Custom Shaders Patch", "Kunos", "Assetto Corsa", "street light"))]
    if more := [f"- {a.line()}" for a in credits if f"- {a.line()}" not in kept]:
        last = max((i for i, ln in enumerate(kept) if ln.startswith("- ")), default=len(kept) - 1)
        kept[last + 1:last + 1] = more
    said = " ".join(re.findall(r"other sources' \((.*?)\)", text))
    if new := [m for m in mixes if m not in said]:
        kept += track_stage.mixed_lines(new)
    return "\n".join([
        f"{title}: a level for BeamNG.drive, generated by mapcreator.", *kept,
        "The trees along the side roads more than 600 m from the route are an estimate: they stand as close together as nearer ones do on ground like that.",
        "side_roads.geojson holds the roads round the route, from OpenStreetMap, as they're drawn here and as the game's traffic "
        "uses them. It's available under the Open Database License (ODbL) 1.0 too.",
        *([f"{road_app.FILE} holds their names, numbers and speed limits, for the app on the game's screen, also under the ODbL 1.0."] if named else []),
        "", "Nothing in this level is a file of the game's own. BeamNG.drive is a trademark of BeamNG GmbH, which has nothing to do with this level.", ""])


def run(job: Job, settings: Settings, work: WorkDir, joined: Sequence[network.Road] = ()) -> dict:
    """The build's last stage, for a job that asks for a level: the level as a zip, checked, without the same files unpacked. Of
    several roads, `joined`, where `work` is the folder of the track that's all of them."""
    stats = build(work, settings, work.stage(STAGE), job.track_id, season=seasons.Season(job.season), waypoints=job.waypoints,
                  lighter=job.lighter_trees, joined=joined)
    root = work.root / STAGE / "levels" / job.track_id
    if wrong := check.problems(root):
        raise ValueError(f"the level isn't right: {'; '.join(wrong[:5])}")
    for made in (root.parent, *(work.root / STAGE / beside for beside in BESIDE_LEVELS)):
        shutil.rmtree(made, ignore_errors=True)  # a road too short for gates has no timed runs
    return stats | {"zip": f"{STAGE}/{job.track_id}.zip"}


def build(work: WorkDir, settings: Settings, out: Path, name: str = "", picture: Path | None = None,
          season: seasons.Season = seasons.Season.SUMMER, waypoints=(), lighter: bool = False, joined: Sequence[network.Road] = ()) -> dict:
    """The level of the finished track in `work` in a `season`, as `out/<name>.zip`, with `picture` in the game's menu. A
    hillclimb is known by the job's `waypoints`; `lighter` is the job's lighter trees; `joined` are the roads of a track that's
    several, each in its own work folder. Returns what it holds."""
    name = name or work.root.name
    level, stats = Level(name, out / "levels" / name), {}
    for old in (level.root, *(out / beside for beside in BESIDE_LEVELS)):
        if old.exists():
            shutil.rmtree(old)
    roads = [OneRoad.read(r.work) for r in joined] or [OneRoad.read(work)]
    first, frame = roads[0], roads[0].scene.frame
    c = {k: np.concatenate([r.c[k] for r in roads]) for k in ("xy", "z")}
    region = region_of(first.work)
    level.mirrored = region.mirrored
    lon, lat = region.to_lonlat().transform(*c["xy"].mean(axis=0))
    for r in roads:
        r.title = track_stage._title(r.work.read_json("01_route", "runs.json"), name, race_track.venue(r.work), waypoints)
    title = first.title + (f" and {len(roads) - 1} joined road{'s' * (len(roads) > 2)}" if joined else "")
    grounds = [s for r in roads for s in (r.scene, r.far)]
    level.look = _season(season, region, c, grounds)
    for r in roads:
        r.look = _month_s_grass(r.work, r.look, level.look.day.month, [r.scene, r.far])
    _draw_ahead(grounds)

    with tempfile.TemporaryDirectory() as scratch:
        for k, r in enumerate(roads):
            stats |= r.read_track(Path(scratch) / str(k))
        if joined:
            beamng_network.share_out(roads, joined)
        memory.give_back()  # each step from here on keeps little of what it takes, which on a long road through a city is a gigabyte
        scene, far = (_as_one([getattr(r, which) for r in roads]) for which in ("scene", "far"))
        scene.materials.setdefault("terrain", Material("terrain", first.look.texture(grass.BY_MATERIAL["terrain"])))  # what a town's yards are
        grid = ground.fitting(c["xy"] - (frame.e0, frame.n0))
        level.across = (grid.size - 1) * grid.cell
        log.info("terrain: %d squares of %g m a side", grid.size, grid.cell)
        mapped = Mapped.read(roads, settings, region, grid)
        land = _terrain(level, grid, region.elevation(settings) if grid.cell == 1 else None, first.c["xy"], scene, far, lambda z, over: mapped.beds(grid, z, roads, over), mapped.on_land)
        memory.give_back()
        waters, as_water = _waters(scene, land, mapped.on_land)
        log.info("water: %d of the game's own objects; %d drawn", len(waters), sum(m.name.startswith("WATER") for m in scene.meshes) - len(as_water))
        walls = _standing([*scene.meshes, *far.meshes])
        drivable, side_roads, streets, bridges = _roads(level, roads, mapped, region, land, "" if joined else title, walls)
        if _clear_the_decks(mapped.decks, [scene, far], lambda xy: grid.height(land.top, xy), [d for r in roads for d in _decks_of(r)]):
            walls = _standing([*scene.meshes, *far.meshes])
        shapely.prepare(mapped.through)
        if feet := _feet_down([*scene.meshes, *far.meshes], lambda xy: np.where(grid.inside(xy), grid.height(land.top, xy), np.nan)):
            log.info("houses whose walls hung over the ground: %d", feet)
        open_road = _side_roads([o for o in drivable if _on_ground(o)], TRACK_OFF_M)
        shapely.prepare(on_decks := _through_decks([*scene.meshes, *far.meshes], mapped.decks))
        painted, on_bridges = _side_lines(level, roads, drivable, mapped, region, bridges)
        dug = 0
        opened, away, higher = _openings(scene, drivable, land)
        if away is not None:
            shapely.prepare(away)
            log.info("openings for side roads: %d", len(shapely.get_parts(away)))
            if higher is not None:
                _raised(level, land, higher.of(grid), [scene, far])
            dug = _dug_out(level, land, opened.meshes, away)
            drivable = _over_openings(drivable, opened, away, higher.up if higher is not None else lambda xy: np.zeros(len(xy)))
        if filled := _filled_at_ends(level, land, mapped.decks, mapped.ways):
            log.info("ground beside the ends of side roads' bridges: %d places filled", filled)
        dug += _dug_out(level, land, [m for m in bridges.meshes if m.name.startswith(f"SIDE_BRIDGE_{SIDE_BRIDGE.upper()}")],
                        ends=side_bridges.across_ends(mapped.decks))
        if dug:
            log.info("ground that stood in side roads' openings and bridges: %d places lowered", dug)

        def left(part: formats.Part, m: Mesh) -> formats.Part | None:
            """What's left of something where a side road has an opening through it."""
            if away is not None and m.name.startswith(STANDS) and not ROUTE_BRIDGE.match(m.name):
                return openings.standing_clear(part, away)
            for way, theirs in ((mapped.through, ROUTE_BRIDGE.match(m.name) or _laid(m) and not _driven(m)), (across, BARRIERS.match(m.name)),
                                (off_side, _laid(m) and not _driven(m))):
                if theirs and part is not None and not way.is_empty:
                    part = openings.standing_clear(part, way) if m.name.startswith(STANDS) else ground.parted(part, way, openings.FINE_M)[0]
            cut = part is not None and away is not None and (m.name.startswith(CUT) or (_laid(m) or _own(m)) and not _driven(m))
            return ground.parted(part, away, openings.FINE_M)[0] if cut else part

        before = {o["name"] for o in drivable if o["drivability"] > 0}
        shapely.prepare(across := _across(drivable, [m for m in scene.meshes if m.renderable and BARRIERS.match(m.name)], mapped.through))
        if not across.is_empty:
            log.info("barriers open for side roads: %d", len(shapely.get_parts(across)))
        # The route's kerb lay on across the deck of a link that leaves its bridge there.
        shapely.prepare(off_side := shapely.intersection(across, shapely.union_all([
            shapely.buffer(shapely.LineString(b.line), b.width / 2 + side_bridges.BESIDE_M, cap_style="flat") for b in mapped.decks])))
        low = _under_bridges(drivable, [*scene.meshes, *far.meshes, *bridges.meshes], mapped.through)
        for walled, what in ((_walled(drivable, walls), "a house"), (low, "a low bridge or its side"),
                             (_into_a_bridge(drivable, bridges.meshes, mapped.lanes), "the next bridge")):
            if not walled:
                continue
            log.info("side roads that %s stands in: %d, of which %d keep their traffic", what, len(walled), sum(map(bool, walled.values())))
            drivable = [o | (dict(zip(("lanesLeft", "lanesRight"), lanes)) if (lanes := walled.get(o["name"], ())) else {"drivability": -1.0} if lanes is None
                             else {}) for o in drivable]
        floors = partial(grid.height, land.z), _floor(land, [*scene.meshes, *opened.meshes], away)
        whole = shapely.box(grid.x0 + 8, grid.y0 + 8, grid.x0 + grid.side - 8, grid.y0 + grid.side - 8)
        dead_ends = (partial(_ahead_of, before), "side roads that lead only to a closed one"), (_cut_off, "roads that lead to no other")
        for which, told in ((_folded, "side roads that fold back over themselves"),
                            (partial(_stepped, floors=floors, decks=mapped.decks), "side roads with a step in them"),
                            (partial(_to_a_car_park, mapped=mapped, box=whole), "slip roads that lead only to a car park"),
                            *dead_ends, *dead_ends):  # twice, as what's cut off can be all that another road led to
            if off := which(drivable):
                log.info("%s: %d", told, len(off))
                drivable = [o | {"drivability": -1.0} if o["name"] in off else o for o in drivable]
        drivable = _one_over_another(drivable)

        lines, edge = [shapely.LineString(r.route.xy) for r in roads], roadside.EDGE_M
        inside = shapely.box(grid.x0 + edge, grid.y0 + edge, grid.x0 + grid.side - edge, grid.y0 + grid.side - edge)
        strip = roadside.strips([np.array(o["nodes"])[:, :2] for o in drivable if o["name"].startswith("road_") and _on_ground(o)], lines, inside)
        beside = beamng_roadside.houses(region, settings, frame, lines, strip, _side_roads(drivable, HOUSE_OFF_M),
                                        lambda xy: grid.height(land.top, xy), Path(scratch))
        memory.give_back()
        mixed = beside.listed(Path(scratch), region)
        lists = {p.name: p.read_bytes() for p in (work.root / track_stage.STAGE).glob("*/*.geojson")}  # what the ODbL has us offer with what's made of it
        if mixed:
            combined.gather([*(work.root / track_stage.STAGE).glob("*/"), Path(scratch)], both := Path(scratch) / "lists.geojson")
            lists[combined.FILE] = both.read_bytes()

        lamps = [lamp for r in roads for lamp in beamng_track.lamps(r.added)]
        solid, bare, small, marks, wide, ponds, falls, rails = [], [], [], [], [], [], [], []
        strung = {wire_fences.POSTS: [], wire_fences.WIRES: []}
        posts = [p for r in roads for x in (r.scene, r.far, *r.extras) for m in x.meshes
                 if m.name.startswith(POSTS) and len(m.triangles) and (p := left(_part(m, ""), m)) is not None]
        guards = {m.name: guard_rails.face(part) for r in roads for x in (r.scene, r.far) for m in x.meshes
                  if m.name.startswith(GUARD) and len(m.triangles) and (part := left(_part(m, ""), m)) is not None}
        for r, s, its in (*((r, s, its) for r in roads for s, its in r.drawn()), (first, bridges, bridges.meshes), (first, opened, opened.meshes),
                          (first, beside.scene, beside.scene.meshes)):
            for m in its:
                if not m.renderable or not m.visible or not len(m.triangles) or m.material in LENSES:
                    continue
                if m.name.startswith("WATER"):
                    if m.name not in as_water:
                        ponds.append(_part(m, _mesh_material(level, s, s.materials[m.material])))
                elif m.name.startswith(WIDE) and not m.name.startswith(LID):
                    part = _part(m, "")
                    far_off, use = ground.beyond(grid, land.z, part), land.over.get(m.name)
                    if far_off is not None:
                        wide += _lying(level, s, far_off, s.materials[m.material], m.name)
                    if use is not None and use.any() and (part := left(ground.dipped(grid, land.z, part, use, land.ends), m)) is not None:
                        bare += _lying(level, s, part, s.materials[m.material], m.name)
                elif m.name.startswith("RAILWAY") and not m.material.startswith(railways.FLUSH):
                    off, on = _railway(_part(m, ""), land, open_road, m.material.startswith("rail"))
                    off = off if off is None or on_decks.is_empty else ground.parted(off, on_decks)[0]
                    for part, kind in ((off, solid), (on, marks)):
                        if part is not None:
                            kind.extend(_lying(level, s, part, s.materials[m.material], m.name))
                elif f"1WALL_{m.name}" in guards and m.material == guard_rails.MATERIAL:
                    if (part := left(_part(m, ""), m)) is not None:
                        rails.append((_lying(level, s, part, s.materials[m.material], m.name), guards[f"1WALL_{m.name}"]))
                elif (string := m.name[:len(wire_fences.POSTS)]) in strung:  # both names are as long
                    strung[string].append(left(_part(m, ""), m))
                    strung_in = s, s.materials[m.material]
                elif not m.name.startswith(LEFT_OUT) and (part := left(_part(m, ""), m)) is not None:
                    of_verge = s is r.scene and m.material == VERGE
                    kind = marks if m.name.startswith(MARKS) else falls if LOOSE.match(m.name) else small if m.name.startswith(NOT_FELT) or any(s is e for e in r.extras) else solid
                    kind.extend(_verge_parts(level, s, part, grid, land.beside, land.names) if of_verge else
                                _lying(level, s, part, s.materials[m.material], m.name))
        roofs = _roofs([(scene, scene.meshes), (far, far.meshes), (beside.scene, beside.scene.meshes)])
    fallen, kinds, rest = loose.things(falls, lambda xy: grid.height(land.top, xy))
    small, posts = small + rest, loose.standing(posts, fallen, kinds)
    fences, *rest = wire_fences.found(*strung.values(), lambda xy: grid.height(land.top, xy))
    small += [p for part, mesh in zip(rest, strung) if part is not None for p in _lying(level, strung_in[0], part, strung_in[1], mesh)]
    log.info("posts and signs that fall over: %d of %d kinds, and %d bays of wire fence", len(fallen), len(kinds), len(fences.bays) if fences else 0)
    layers = _under_side_roads(level, land, drivable, first.look)
    if (bays := _bays(roads, land)) or streets:
        level.put(street_names.FILE, formats.as_json(street_names.sites(name, streets, bays)))
    memory.give_back()
    trees, trunks = _forest(level, roads, land, drivable, lighter, strip, [replace(b, poly=shapely.transform(b.poly, lambda xy: xy - (frame.e0, frame.n0))) for b in beside.chosen])
    memory.give_back()
    cover = _grass(level, scene, first.look, land.names)
    town = _sounds(level, land, roads, [*far.meshes, *beside.scene.meshes], first.look, trees, waters)
    spawns = []
    for r in roads:
        ends, along = _spawns(r.route, r.title, r.ways, r.pits, r.key), _starts_on_the_way(r, mapped)
        spawns += [*ends, *([] if r.key else _start_between(r.route, r.title, r.ways[0].closed, [at[:2] for *_, at, _ in ends], bool(along))), *along]

    level.objects("sky_and_sun", _sky(lat, lon, level.look))
    level.objects("built", _statics(level, "built", solid, felt=True, px=SOLID_PX) + _statics(level, "ground", bare, felt=True, px=SOLID_PX, drawn_on=True) + _statics(level, "marks", marks, felt=False, px=SOLID_PX)
                  + _statics(level, "rails", [p for seen, _ in rails for p in seen], felt=False, px=SOLID_PX, posts=[face for _, face in rails])
                  + _statics(level, "small", small, felt=False, px=SMALL_PX, posts=posts))
    if fallen or fences:
        level.objects(loose.GROUP, _loose(level, fallen, kinds, fences, lambda part: _lying(level, strung_in[0], part, strung_in[1], wire_fences.POSTS)))
    level.objects("far", _statics(level, "far", wide, felt=False, px=1, tile_m=20_000.0) + _drawn_water(level, ponds))
    del solid, bare, small, marks, falls, posts, rails, strung, wide, ponds  # they're in the level's files now, and a city's are half a gigabyte
    memory.give_back()
    level.objects("water", waters)
    level.objects("roads", _shared_out(level, [piece for o in drivable for piece in _in_pieces(_spaced(o), grid.cell)] + list(map(_spaced, painted)), grid.cell) + on_bridges)
    level.objects("street_lights", _street_lights(level, lamps))
    junctions = [j for r in roads for j in beamng_track.junctions(r.work, r.scene, r.route) if r.holds(j.at[None])[0]]
    level.objects("traffic_lights", _traffic_lights(level, _on_the_roads([replace(j, number=k) for k, j in enumerate(junctions)], drivable)))
    level.objects("speed_cameras", _speed_cameras(level, roads))
    pumps = beamng_track.pumps([s for r in roads for s in (r.scene, r.far)])
    level.objects("petrol_stations", _petrol_stations(level, pumps))
    level.objects("vegetation", ([{"class": "Forest", "name": "theForest", "lodReflectScalar": 2}] if trees else []) + cover)
    level.objects("PlayerDropPoints", [
        {"class": "SpawnSphere", "name": n, "dataBlock": "SpawnSphereMarker", "position": formats.rounded(at),
         "rotationMatrix": formats.facing(d), "radius": 1, "sphereWeight": 1, "indoorWeight": 1, "outdoorWeight": 1}
        for n, _, at, d in spawns])
    pictures = beamng_pictures.Pictures(_from_above(level, scene, land, layers, drivable, trunks, *roofs),
                                        [r.route.xy for r in roads], level.mirrored, picture and Image.open(picture))
    level.put("preview.jpg", pictures.level())
    level.put(NAVIGATION, pictures.navigation())
    level.objects("terrain", [land.block | {"minimapImage": level.path(NAVIGATION)}])
    for n, _, at, d in spawns:
        level.put(f"previews/{n}.jpg", pictures.start(at, d))
    paint, zones = _drift_zones(level, roads, pictures)
    if zones:
        level.objects(drift_zones.FOLDER, paint)
    if town:
        level.objects("sounds", town)
    memory.give_back()
    _road_names(level, roads, drivable, mapped, region.rules.mph)
    stops, buses = _bus_routes(level, roads, pictures)
    if buses:
        level.objects(bus_routes.GROUP, stops)
    level.list_groups()
    for folder, made in level.materials.items():
        level.put(f"{folder}/main.materials.json", formats.materials_json(made.values()))

    runs, stages, against, chases, runaways, loads = (
        sum(f(level, r.route, r.title, [replace(way, key=way.key + r.key) for way in r.ways], pictures) for r in roads)
        for f in (_timed_runs, _rally_stages, _races, _chases, _runaways, partial(_deliveries, pumps=pumps)))
    km = f"{sum(float(r.c['s'][-1]) for r in roads) / 1000:.1f} km"
    length = f"{km} of {'real roads' if joined else 'a real road'}"
    where = _whereabouts(region, c)
    level.beside(plates.BESIDE.format(level.name), plates.sheet(where))
    level.put("info.json", formats.as_json({
        # With its length, as the game has all levels of one title on one card: two maps of a road couldn't be told apart.
        "title": f"{title}{f' in {season}' if season != seasons.Season.SUMMER else ''}, {km}", "description": f"{length} in {where}, made from open data.", "authors": "mapcreator",
        "size": [int(grid.side), int(grid.side)], "previews": ["preview.jpg"], "defaultSpawnPointName": "spawns_default",
        "spawnPoints": [{"translationId": words, "description": words, "objectname": n, "preview": f"previews/{n}.jpg"} for n, words, *_ in spawns],
        "supportsTraffic": True, "supportsTimeOfDay": True, **_country(region),
        "defaultDate": _date(level.look),  # what the game's menu starts a level with, whatever its sky says. Without one it's a day in June
        "biome": "Temperate", "roads": "Rural", "suitablefor": "Cruising", "features": ""}, indent=1))
    level.put("ATTRIBUTION.txt", _notes(work, title, beside.credits(region), ("buildings",) if mixed else (), road_app.FILE in level.files))
    level.put("side_roads.geojson", formats.as_json(side_roads))
    for local, data in sorted(lists.items()):
        level.put(local, data)

    memory.give_back()  # the level's files are there twice while they're zipped, and a build server may keep them in memory too
    zip_path = _zipped(level, out / f"{name}.zip")
    return stats | {"level": name, "terrain": [grid.size, grid.cell], "ground": land.names, "trees": trees, "roads": len(drivable), "timed_runs": runs,
                    "rally_stages": stages, "races": against, "chases": chases, "runaways": runaways, "deliveries": loads, "drift_zones": zones, "bus_routes": buses, "fall_over": len(fallen),
                    "fence_bays": len(fences.bays) if fences else 0,
                    "shapes": sum(f.endswith(".dae") for f in level.files), "files": len(level.files),
                    "zip_mb": round(zip_path.stat().st_size / 1e6, 1)}


def _sounds(level: Level, land: Land, roads: list[OneRoad], houses: list[Mesh], look: grass.Look, trees: dict[str, int], waters: list[dict]) -> list[dict]:
    """The files that name the game's own sounds for this country, its rivers and its sea. Returns the boxes over its towns."""
    if trees:  # the game plays the wind from them
        strip = shapely.union_all([shapely.buffer(shapely.LineString(r.route.xy).simplify(5), reach.SCENERY_M) for r in roads])
        level.put(sounds.FOREST, sounds.forest(sounds.country(look.key, trees, strip.area / 1e4)))
    near = shapely.union_all([shapely.buffer(shapely.LineString(r.route.xy).simplify(5), sounds.HEARD_M) for r in roads])
    shore = [] if land.sea is None else sounds.shores(land.grid, land.top, land.sea, near)
    if heard := sounds.waters(level.name, waters, shore, land.sea or 0.0):
        level.put(sounds.RIVERS, heard)
    return sounds.towns(_corners(m for m in houses if m.name.startswith("BUILDING_ROOF")))


def _as_one(scenes: list[Scene]) -> Scene:
    """The joined roads' scenes as one, for what's made of the whole level's: their names are apart by now."""
    if len(scenes) == 1:
        return scenes[0]
    out = Scene(scenes[0].frame, [m for s in scenes for m in s.meshes])
    for s in reversed(scenes):
        out.materials |= s.materials
        out.textures |= s.textures
    return out


def _season(season: seasons.Season, region, c, scenes: list[Scene]) -> seasons.Look:
    """How the level looks in its season: where the snow lies, by the track's own snow line."""
    line, h0 = region.snow_line(c["xy"]) if region.snow_line is not None else None, scenes[0].frame.h0
    top = max((float(m.positions[:, 1].max()) for s in scenes for m in s.meshes if m.renderable and len(m.positions)), default=0.0)
    return seasons.look(season, line, h0, float(np.median(c["z"])), top + h0,
                        getattr(region, "north", False))


def _month_s_grass(work: WorkDir, look: grass.Look, month: int, scenes: list[Scene]) -> grass.Look:
    """Give the scenes' materials the pictures they have in a month, as an ordinary track's script does by the game's date
    (`core.grass_year`). Returns the look of that month's grass."""
    state = grass_year.states(look, track_stage._grass_months(work))[month - 1]
    if state is None:
        return look
    now = grass_year.textures(look, state, {name: m.texture for s in scenes for name, m in s.materials.items()})
    for s in scenes:
        s.materials |= {name: replace(m, texture=now[name]) for name, m in s.materials.items() if name in now}
    return grass.in_month(look, state)


def _country(region: regions.Region) -> dict:
    """What the game picks its traffic's cars and police by, and the rules they keep. Cars keep left here: `turn_over` changes that."""
    america = region.country == "United States"
    known = {"United States": "usa", "Germany": "germany", "France": "france"}.get(region.country)  # with police of their own
    return {"country": f"levels.common.country.{known}" if known else "United Kingdom" if region.key == "gb" else region.country,
            "region": "northAmerica" if america else "europe" if region.north else "asiaPacific",
            "roadRules": {"rightHandDrive": True, "turnOnRed": america}}


def _whereabouts(region, c) -> str:
    """The state, or the country, that a road is in."""
    lonlat = region.to_lonlat().transform(*c["xy"][::50].T)
    return police_car.state_name(region, list(zip(*lonlat)))


def region_of(work: WorkDir) -> regions.Region:
    """The region the track was built in, from its own route: one that only a job file can ask for too."""
    line = work.read_json("01_route", "route.geojson")["features"][0]["geometry"]["coordinates"]
    return regions.job_region([Waypoint(lon=p[0], lat=p[1]) for p in (line[0], line[-1])])


def _roofs(scenes: list[tuple[Scene, list[Mesh]]]) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of the houses' roofs, and each one's colour."""
    roofs, of = [np.zeros((0, 3, 3))], [np.zeros((0, 3))]
    for s, meshes in scenes:
        for m in meshes:
            if m.name.startswith("BUILDING_ROOF") and len(m.triangles):
                roofs.append(_corners([m]))
                of.append(np.tile(textures.mean_colour(_picture_of(s, s.materials[m.material].texture).convert("RGB")), (len(m.triangles), 1)))
    return np.concatenate(roofs), np.concatenate(of)


def _from_above(level: Level, scene: Scene, land: Land, layers: np.ndarray, roads: list[dict], trees: np.ndarray, *roofs) -> from_above.Land:
    """What there is to see from above, for the level's pictures. `roofs`: `_roofs`."""
    @lru_cache
    def mean(texture: str, state: int, name: str) -> np.ndarray:
        im = _picture_of(scene, texture).convert("RGB")
        colour = textures.mean_colour(seasons.snowed(im, name, state) if state else im)
        return (colour + HAZE * (colour.mean() - colour)) * np.clip(BRIGHT / colour.max(), 1, GROUND_LIGHT)

    colours = np.full((256, 3), 128.0)
    for k, name in enumerate(land.names):
        source, state = _source(name)
        texture = scene.materials[source].texture if source in scene.materials else grass.BY_MATERIAL[source].texture
        colours[k] = (from_above.WATER if name == UNDER_WATER else from_above.GRAVEL if name in (UNDER_LOOSE, UNDER_GRAVEL) else
                      from_above.SEALED if name in FEELS else mean(texture, state, source))
    lines = [(np.array(r["nodes"])[:, :2], float(r["nodes"][0][3]), not r["material"].endswith("gravel")) for r in roads if r["name"].startswith("road_")]
    return from_above.Land(land.grid, land.top, layers, colours, lines, trees, *roofs)


def _zipped(level: Level, path: Path) -> Path:
    """The level as the zip a player puts in the game's mods folder."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for local in sorted(level.files):
            z.write(level.root / local, f"levels/{level.name}/{local}")
        for path_in_zip in sorted(level.others):
            z.write(level.root.parent.parent / path_in_zip, path_in_zip)
    return path
