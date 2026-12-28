"""A finished track's work folder made into a level for BeamNG.drive (`docs/beamng.md`).

No build runs this yet, and it changes nothing in the folder it reads: `scripts/beamng_level.py` calls it by hand. It reads what
the mesh, scenery and track stages wrote, so a road, its houses and its trees are the ones the ordinary track has.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from mapcreator import cpus, regions
from mapcreator.config import Settings
from mapcreator.core import far_ground, grass, grassfx, section, sprites, textures, treefx
from mapcreator.core.beamng import dds, formats, from_ac, ground, persistent_id, plants
from mapcreator.core.scene import Material, Scene
from mapcreator.pipeline import beamng_track, mesh_stage, profile_stage, race_track, scenery_stage, section_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import roads as osm_roads

log = logging.getLogger(__name__)

TILE_M = 500.0
# What an ordinary track closes its side roads with, and its invisible walls: here a car can turn off and drive on.
LEFT_OUT = ("1WALL", "CLOSURE", "POLICE", "TRACKTAPE", "TRACKMOUTH", "WATER")
OWN, LID = "1GRASS_T", "1GRASS_TUNNEL"  # the track's own ground, and what lies over a tunnel's box
FAR = ("FARGROUND", "HORIZON")  # the scenery stage's country past the track's own ground
WIDE = (OWN, *FAR)  # ground the terrain takes the place of, but for what's outside it
# Drawn, and driven through: thin or small things, whose shapes would cost the game more to feel than they're worth.
NOT_FELT = ("FURNITURE", "SIGNAL", "SIGN", "BUSSTOP", "FENCE", "LETTERBOX", "TGSI", "POWER_WIRES", "LANDMARK_FAR", "TRAMWIRE",
            "RAILWIRE", "STREET_ITEMS", "PIT_BOARDS", "BRAKEBOARD", "MARSHAL", "SPORTS_SHEET", "FARM", "STAGEBOARD", "SPECTATORS",
            "KS_START_LIGHT")
# Paint, wear and other marks on the road, a hair over it: driven over without a bump, and drawn from as far as the road is.
MARKS = ("WEAR", "LANES", "STARTLINE", "RACEPAINT", "RUBBER", "ROADFADE", "GROUND_HEMS")
SOLID_PX, SMALL_PX = 1, 150  # the least height on screen, in pixels, a 500 m tile of each is drawn at
SOFT = ("grass", "terrain")  # the materials of what's laid that grass may come up through
UNDER = "under_road"  # the terrain material under the road and all that's paved: out of sight, and no grass grows through it
# How a surface feels under a tyre: the game's own ground models, by what our materials' names begin with.
GROUND_MODELS = (("road", "ASPHALT"), ("pit_asphalt", "ASPHALT"), ("paddock_seal", "ASPHALT"), ("paddock_concrete", "CONCRETE"),
                 ("paddock_gravel", "GRAVEL"), ("paddock_dirt", "DIRT"), ("gravel_trap", "GRAVEL"), ("ripple", "CONCRETE"),
                 ("bridge", "CONCRETE"), ("kerb", "CONCRETE"), ("footpath_concrete", "CONCRETE"), ("footpath", "ASPHALT"),
                 ("gravel", "GRAVEL"), ("dirt", "DIRT"), ("terrain_paved", "ASPHALT"), ("terrain_street", "ASPHALT"),
                 ("terrain_gravel", "GRAVEL"), ("terrain_sand", "SAND"), ("terrain_cut", "DIRT"), ("terrain_bare", "DIRT"),
                 ("terrain_forest", "DIRT"), ("terrain", "GRASS"), ("grass", "GRASS"), ("rail", "METAL"))
# The verges' own grass is greener than most ground beside it, which shows where no tufts stand on the edge between them:
# how far (0 to 1) its colour goes to that ground's, and how much darker the game draws ground. Beside bare or paved ground
# it goes to the pasture's.
VERGE = "grass"
VERGE_LIKE_GROUND, GROUND_SHADE = 0.75, 0.93
GREEN_GROUND = ("terrain", "terrain_tussock", "terrain_woodland", "terrain_rough", "terrain_forest", "terrain_bracken")
ROUGHNESS = (("water", 0.05), ("far_water", 0.05), ("rail", 0.45), ("solar", 0.2), ("wall_office_glass", 0.25),
             ("wall_shopfront", 0.35), ("roof", 0.7), ("power", 0.6))
METALLIC = (("rail", 0.8), ("power_metal", 0.6))
BOTH_SIDES = ("fence", "power_cable", "farm")

# Side roads drawn and driven by the game's traffic: lanes, width where OpenStreetMap has none (m) and how willingly the
# game's own drivers use them (0 to 1).
SIDE_ROADS = {"motorway": (2, 7.4, 1.0), "trunk": (2, 7.0, 1.0), "primary": (2, 7.0, 1.0), "secondary": (2, 6.4, 1.0),
              "tertiary": (2, 6.4, 0.9), "unclassified": (2, 6.0, 0.8), "residential": (2, 7.0, 0.8), "living_street": (1, 5.0, 0.5)}
NODE_EVERY_M = 12.0
# A street light at night: how bright (candela), as the game's documentation has one 10 m up, and as bright on the road from a
# lower one; and its cone's inner and outer angles, wide enough for one lamp's light to reach the next's.
LAMP_CD, LAMP_DEG = {"main": 20_000, "local": 7_700}, (60, 140)
JOINS_M = 12.0  # a side road's end this near the route's middle joins it there
MIDDLE_M = 0.8  # a start this near the road's middle isn't in a lane
WIDEST_HALF_M = 4.0  # half a road of two lanes: a player starts in the middle of the left one, however much wider it is


@dataclass
class Level:
    """One level, each file of it written to its folder as it's made: a long road's are over a gigabyte together."""
    name: str
    root: Path  # its folder, `levels/<name>`
    files: set[str] = field(default_factory=set)
    materials: dict[str, dict] = field(default_factory=dict)  # folder -> name -> material
    pictures: dict[str, str] = field(default_factory=dict)

    def path(self, local: str) -> str:
        return f"/levels/{self.name}/{local}"

    def put(self, local: str, data: bytes | str) -> None:
        formats.write(self.root / local, data)
        self.files.add(local)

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
        """One group of the level's objects, `group` as "level_objects/water"."""
        parent = group.rsplit("/", 1)[-1]
        for o in items:
            o.setdefault("persistentId", persistent_id(self.name, group, o["name"]))
            o["__parent"] = parent
        self.put(f"main/MissionGroup/{group}/items.level.json", formats.lines(items))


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


def _draw_ahead(scenes: list[Scene]) -> None:
    """The pictures the scenes' materials take from our library, as many at a time as there are processors: about a second
    each."""
    wanted = {m.texture for s in scenes for m in s.materials.values() if m.texture not in s.textures}
    with ThreadPoolExecutor(cpus.count()) as pool:
        list(pool.map(_drawn, sorted(wanted | {"asphalt", "gravel_road_narrow"})))


def _mesh_material(level: Level, scene: Scene, mat: Material) -> str:
    """One of our materials in the level, by its name there."""
    name = f"{level.name}_{mat.name}"
    if name in level.materials.get("art/shapes/world", {}):
        return name
    im = _picture_of(scene, mat.texture)
    cut = mat.kind != "opaque"
    colour, opacity = level.cut_out(mat.texture, im, uprights=mat.uprights) if cut else (level.picture(mat.texture, im), "")
    return level.material("art/shapes/world", formats.material(
        name, colour, opacity=opacity, roughness=_first(ROUGHNESS, mat.name, 0.9),
        metallic=_first(METALLIC, mat.name, 0.0), alpha_ref=127 if mat.kind == "alpha_test" else 0, blend=mat.kind == "alpha_blend",
        both_sides=cut or mat.name.startswith(BOTH_SIDES), ground=_first(GROUND_MODELS, mat.name, "")))


def _part(m, material: str) -> formats.Part:
    return formats.Part(material, from_ac(m.positions), from_ac(m.normals), np.asarray(m.uvs, float), np.asarray(m.triangles))


def _verge_parts(level: Level, scene: Scene, part: formats.Part, grid: ground.Grid, beside: np.ndarray, names: list[str]) -> list[formats.Part]:
    """A piece of verge as one part for each kind of ground beside it, its grass coloured towards that ground's. `beside`:
    the nearest ground at every post, as an index into `names`."""
    at = np.round((part.pos[part.tri].mean(axis=1)[:, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int).clip(0, grid.size - 1)
    kind, out = beside[at[:, 1], at[:, 0]], []
    for k in np.unique(kind):
        name = names[k] if k < len(names) and names[k] in GREEN_GROUND else GREEN_GROUND[0]
        used, tri = np.unique(part.tri[kind == k], return_inverse=True)
        out.append(formats.Part(_verge_material(level, scene, name), part.pos[used], part.nrm[used], part.uv[used], tri.reshape(-1, 3)))
    return out


def _verge_material(level: Level, scene: Scene, ground_name: str) -> str:
    name = f"{level.name}_{VERGE}_by_{ground_name}"
    if name in level.materials.get("art/shapes/world", {}):
        return name
    im = _picture_of(scene, scene.materials[VERGE].texture).convert("RGB")
    texture = scene.materials[ground_name].texture if ground_name in scene.materials else grass.BY_MATERIAL[ground_name].texture
    want = np.array(textures.mean_colour(_picture_of(scene, texture).convert("RGB"))) * GROUND_SHADE
    tint = 1 + VERGE_LIKE_GROUND * (want / np.maximum(textures.mean_colour(im), 1) - 1)
    im = Image.fromarray(np.clip(np.asarray(im, float) * tint, 0, 255).round().astype(np.uint8))
    return level.material("art/shapes/world", formats.material(
        name, level.picture(f"{VERGE}_by_{ground_name}", im), ground=_first(GROUND_MODELS, VERGE, "")))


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


def _statics(level: Level, kind: str, parts: list[formats.Part], *, felt: bool, px: int, tile_m: float = TILE_M) -> list[dict]:
    """Shapes for `parts`, one a square of the map, and the objects that stand them there."""
    out = []
    for (i, j), mine in sorted(_tiles(parts, tile_m).items()):
        at = np.array([(i + 0.5) * tile_m, (j + 0.5) * tile_m, 0.0])
        name = f"{kind}_{i}_{j}".replace("-", "m")
        for p in mine:
            p.pos = p.pos - at
        level.put(f"art/shapes/world/{name}.dae", formats.dae([(px, mine)]))
        collision = "Visible Mesh Final" if felt else "None"
        out.append({"class": "TSStatic", "name": name, "position": formats.rounded(at), "rotationMatrix": formats.turned(0),
                    "scale": [1, 1, 1], "shapeName": level.path(f"art/shapes/world/{name}.dae"), "collisionType": collision,
                    "decalType": "None", "useInstanceRenderData": False})
    return out


# -- the ground ----------------------------------------------------------------------

def _corners(meshes) -> np.ndarray:
    tri = [from_ac(np.asarray(m.positions, float))[np.asarray(m.triangles)] for m in meshes if len(m.triangles)]
    return np.concatenate(tri) if tri else np.zeros((0, 3, 3))


def _height_data(dem, frame, grid: ground.Grid) -> np.ndarray:
    """The height data at every post (level z)."""
    across = np.arange(grid.x0, grid.x0 + grid.side + 1, 250.0) + frame.e0
    for y in np.arange(grid.y0, grid.y0 + grid.side + 1, 500.0) + frame.n0:
        dem.load_corridor(np.column_stack([across, np.full(len(across), y)]), 300.0)
    z = np.empty((grid.size, grid.size), np.float32)
    for at in range(0, grid.size, 256):
        x, y = grid.points(slice(at, at + 256))
        z[at:at + 256] = dem.sample(x + frame.e0, y + frame.n0) - frame.h0
    return z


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


def _own(m) -> bool:
    return m.name.startswith(OWN) and not m.name.startswith(LID)


def _laid(m) -> bool:
    """Whether a mesh is laid on the ground: what a car drives on in the ordinary track, by its number there, and kerbs and
    gravel traps, whose number is on an unseen mesh of their own."""
    return m.renderable and not _own(m) and (
        m.name.startswith(("KERB", "PATCH")) or m.name[:1].isdigit() and not m.name.startswith("1WALL"))


def _laid_over(grid: ground.Grid, own: list, laid: np.ndarray) -> dict[str, np.ndarray]:
    """Which triangles of the track's own ground lie over the terrain: those near anything laid (`ground.OWN_GROUND_M`),
    inside the terrain."""
    reach = ground.OWN_GROUND_M.get(grid.cell, 0.0)
    if not reach or not len(laid):
        return {}
    near = None if np.isinf(reach) else cKDTree(np.unique(np.round(laid[:, :, :2].reshape(-1, 2)), axis=0))
    out = {}
    for m in own:
        if len(m.triangles):
            tri = _corners([m])
            use = grid.inside(tri).all(axis=1)
            if near is not None:
                use[use] = near.query(tri[use].mean(axis=1)[:, :2], distance_upper_bound=reach, workers=cpus.count())[0] < reach
            out[m.name] = use
    return out


def _terrain(level: Level, grid: ground.Grid, dem, scene: Scene, far: Scene) -> Land:
    """The terrain block, its files and materials. `dem` is read for a level with a height every metre: past the track's own
    ground a coarser one has the far ground's heights."""
    own = [m for m in scene.meshes if _own(m)]
    built, _ = ground.rasterise(grid, _corners(own))
    over = [m for m in scene.meshes if _laid(m)]
    laid_on = _corners(over)
    laid, _ = ground.rasterise(grid, laid_on)
    water, _ = ground.rasterise(grid, _corners(m for m in scene.meshes if m.name.startswith("WATER")))
    holes = ground.squares(grid, _corners(m for m in over if m.name.startswith(LID)))
    mine = _laid_over(grid, own, laid_on)
    covered, ends = np.zeros_like(holes), np.zeros(0, complex)
    if grid.cell == 1:
        top = z = ground.heights(grid, _height_data(dem, scene.frame, grid), built, laid, water)
        z = ground.sunk(grid, z, laid_on, np.full(len(laid_on), ground.UNDER_M[0] / 2), holes)
    else:
        beyond, _ = ground.rasterise(grid, _corners(m for m in far.meshes if m.name.startswith(FAR)))
        flat = ground.under_decks(laid, built)
        top = z = ground.joined(np.where(np.isfinite(flat), flat, built), beyond, grid.cell)
        own_on = np.concatenate([_corners([m])[mine[m.name]] for m in own if m.name in mine])
        covered = ground.squares(grid, own_on)
        ends = np.unique(ground.corners(np.concatenate([_corners([m])[~mine[m.name]] for m in own if m.name in mine])))
        z = ground.sunk(grid, z, np.concatenate([laid_on, own_on]),
                        np.repeat([ground.UNDER_M[1], ground.CLEAR_M], [len(laid_on), len(own_on)]), holes)
    hard = _corners(m for m in over if m.material not in SOFT)

    # What it's covered in: our ground's classes, and past them the far ground's.
    like = {far_ground.OPEN: far.materials[far_ground.OPEN].texture if far_ground.OPEN in far.materials else "",
            far_ground.TREES: "ground_canopy", far_ground.TOWN: "ground_street", far_ground.WATER: "ground_wet"}
    by_texture = {m.texture: m.name for m in scene.materials.values() if m.name in grass.BY_MATERIAL}
    wide = [(m, m.material) for m in own] + [(m, by_texture.get(like.get(m.material, ""), "terrain")) for m in far.meshes
                                             if m.name.startswith(FAR)]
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
    names.append(UNDER)
    if grid.cell == 1:
        hard = ndimage.binary_dilation(np.isfinite(ground.rasterise(grid, hard)[0]), np.ones((3, 3), bool)) & np.isfinite(laid)
    else:
        hard = ground.squares(grid, hard)
    layers[hard] = len(names) - 1
    layers[holes] = formats.HOLE

    stored, low, span = ground.stored(z)
    called = [_layer(level, n) for n in names]
    level.put("theTerrain.ter", formats.ter(stored, layers, called))
    level.put("theTerrain.terrain.json", json.dumps(formats.ter_json(level.name, "theTerrain.ter", grid.size, called), indent=1))
    _terrain_materials(level, scene, names)
    block = {"class": "TerrainBlock", "name": "theTerrain", "position": formats.rounded([grid.x0, grid.y0, low]),
             "terrainFile": level.path("theTerrain.ter"), "materialTextureSet": f"{level.name}_texture_set", "squareSize": grid.cell,
             "maxHeight": span, "screenError": 16, "castShadows": True}
    # What the game has after rounding, for everything that stands on it.
    z = stored.astype(np.float32) * (span / formats.HEIGHT_STEPS) + low
    return Land(grid, block, z, names, beside, z if grid.cell == 1 else top, mine, ends, covered)


TERRAIN_PX = 1024


def _layer(level: Level, name: str) -> str:
    """A ground material's name in the level: never one a mesh's material has too, as our verge's and our ground's are."""
    return f"{level.name}_ground_{name.removeprefix('terrain_')}"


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
        source = "terrain" if name == UNDER else name
        ground_class = grass.BY_MATERIAL[source]
        texture = scene.materials[source].texture if source in scene.materials else ground_class.texture
        im = _picture_of(scene, texture).convert("RGB").resize((px, px), Image.Resampling.LANCZOS)
        level.material(folder, formats.terrain_material(
            _layer(level, name), _first(GROUND_MODELS, source, "GRASS"),
            shared | {"colour": level.ground_picture(texture, im)}, ground_class.tile_m))
    level.material(folder, {"name": f"{level.name}_texture_set", "class": "TerrainMaterialTextureSet",
                            "persistentId": persistent_id("texture set", level.name), "baseTexSize": [px, px],
                            "macroTexSize": [px, px], "detailTexSize": [px, px]})


# -- trees and grass -------------------------------------------------------------------

def _forest(level: Level, work: WorkDir, scene: Scene, land: Land, without: list[tuple[float, float]]) -> dict[str, int]:
    """The trees, stood on the ground this level has, less those at `without` (our x and z). Returns how many of each kind."""
    placement = work.root / scenery_stage.STAGE / "treefx" / "placement.npz"
    if not placement.exists():
        return {}
    p = dict(np.load(placement))
    keep = np.ones(len(p["model"]), bool)
    if without:
        gone = cKDTree(without)
        keep = gone.query(p["pos"][:, [0, 2]])[0] > track_stage.DROPPED_TREE_M
    built = track_stage._tree_ground(work, scene)
    pos = np.array(p["pos"], float)
    if built is not None:
        stand = built(pos[:, [0, 2]])
        pos[:, 1] = np.where(np.isfinite(stand), stand, pos[:, 1])
    pos, grid = from_ac(pos), land.grid
    on_terrain = grid.inside(pos)  # and not on the track's own ground laid over it
    at = np.floor((pos[on_terrain, :2] - (grid.x0, grid.y0)) / grid.cell).astype(int)
    on_terrain[on_terrain] = ~land.covered[at[:, 1], at[:, 0]]
    pos[on_terrain, 2] = grid.height(land.z, pos[on_terrain])
    names = [str(n) for n in p["names"]]
    definitions, count, materials = {}, {}, {}
    for k, kind in enumerate(names):
        mine = np.flatnonzero(keep & (p["model"] == k))
        if not len(mine):
            continue
        model = treefx.model(kind)
        for m in {m for lod in model.lods for m in lod} - set(materials):
            im, cut = plants.PICTURES[m](), m in plants.CUT_OUT
            folder = "art/shapes/trees"
            colour, opacity = level.cut_out(m, im, folder) if cut else (level.picture(m, im, folder), "")
            materials[m] = level.material(folder, formats.material(
                f"{level.name}_{m}", colour, opacity=opacity, alpha_ref=127 if cut else 0, both_sides=cut,
                roughness=0.85, ground="" if cut else "WOOD", leaf=cut))
        name = f"{level.name}_{kind}"
        level.put(f"art/shapes/trees/{kind}.dae", plants.shape(model, materials))
        definitions[name] = plants.definition(name, level.path(f"art/shapes/trees/{kind}.dae"), model) | {
            "persistentId": persistent_id("tree", name)}
        level.put(f"forest/{name}.forest4.json", formats.lines(
            {"type": name, "pos": formats.rounded(pos[i]), "rotationMatrix": formats.turned(p["angle"][i]),
             "scale": round(float(p["size"][i]), 3)} for i in mine))
        count[kind] = len(mine)
    level.put("art/forest/managedItemData.json", json.dumps(definitions, indent=1))
    return count


def grass_atlas(look: grass.Look) -> str:
    """Whose grass pieces a look grows: a summer look draws a green one's (`grassfx.LAYOUTS`)."""
    return look.plants or look.key


def _grass(level: Level, scene: Scene, look: grass.Look, names: list[str]) -> list[dict]:
    out = []
    atlas = grassfx.atlas(look=grass_atlas(look))
    folder = "art/shapes/groundcover"
    for name in names:
        ground_class = grass.BY_MATERIAL.get(name)
        if ground_class is None or look.config(ground_class)[0] is None:
            continue
        texture = scene.materials[name].texture if name in scene.materials else ground_class.texture
        im = plants.tinted(atlas, textures.mean_colour(_picture_of(scene, texture).convert("RGB")))
        colour, opacity = level.cut_out(f"grass_{name}", im, folder, opacity="grass_o")
        material = level.material(folder, formats.material(
            f"{level.name}_grass_{name}", colour, opacity=opacity, alpha_ref=100, both_sides=True, roughness=0.95,
            leaf=True))
        out.append(plants.cover(f"cover_{name}", _layer(level, name), material, ground_class, look))
    return out


# -- roads the game's own traffic knows ----------------------------------------------------

def _nodes(line: shapely.LineString, every: float = NODE_EVERY_M) -> np.ndarray:
    """Points along a line: its own corners, and between them no gap over `every`."""
    return np.asarray(shapely.segmentize(line, every).coords)[:, :2]


def _decal_road(level: Level, name: str, xy: np.ndarray, z: np.ndarray, width: float, material: str, drivability: float, *,
                lanes: int = 2, one_way: bool = False, over_objects: bool = False, priority: int = 10,
                looped: bool = False) -> dict:
    left = 0 if one_way else lanes // 2
    nodes = np.column_stack([xy, z, np.full(len(xy), width)])
    return {"class": "DecalRoad", "name": name, "position": formats.rounded(nodes[0, :3]), "material": material,
            "nodes": [formats.rounded(n) for n in nodes], "textureLength": 12, "breakAngle": 3, "renderPriority": priority,
            "improvedSpline": True, "smoothness": 0.5, "overObjects": over_objects, "drivability": drivability,
            "autoLanes": False, "lanesLeft": left, "lanesRight": max(lanes - left, 1), "oneWay": one_way,
            "startEndFade": [0, 0], "distanceFade": [0, 0], "looped": looped}


def _roads(level: Level, settings: Settings, region, scene: Scene, c, sec, land: Land) -> tuple[list[dict], dict]:
    """The route, unseen under its own mesh, and the mapped roads round it, drawn on the ground. Returns the objects and the
    side roads as GeoJSON: they're OpenStreetMap's."""
    folder, frame, grid = "art/road", scene.frame, land.grid
    clear = Image.new("L", (16, 16), 0)
    unseen = level.material(folder, formats.material(
        f"{level.name}_unseen", level.picture("unseen", Image.new("RGB", (16, 16), (128, 128, 128)), folder),
        opacity=level.picture("unseen_o", clear, folder, "data"), alpha_ref=255, blend=True))
    seal = level.material(folder, formats.material(
        f"{level.name}_side_road", level.picture("side_road", _drawn("asphalt"), folder), roughness=0.9))
    loose = level.material(folder, formats.material(
        f"{level.name}_side_road_gravel", level.picture("side_road_gravel", _drawn("gravel_road_narrow").transpose(
            Image.Transpose.ROTATE_90), folder), roughness=0.95))
    xy = c["xy"] - (frame.e0, frame.n0)
    closed = race_track.is_closed(c["xy"])
    step = np.unique(np.append(np.arange(0, len(xy), 10), len(xy) - 1))
    if closed:  # the last place is the first again
        step = step[:-1][c["s"][-1] - c["s"][step[:-1]] > 3]
    width = float(np.median(sec["half_left"] + sec["half_right"]))
    out = [_decal_road(level, "route", xy[step], c["z"][step] - frame.h0, round(width, 1), unseen, 1.0, over_objects=True, priority=1,
                       looped=closed)]

    route = shapely.LineString(xy)
    lonlat, to_xy = region.to_lonlat(), region.to_xy()
    cx, cy = grid.x0 + np.array([0, grid.side]) + frame.e0, grid.y0 + np.array([0, grid.side]) + frame.n0
    lon, lat = lonlat.transform(cx[[0, 0, 1, 1]], cy[[0, 1, 0, 1]])
    data = osm_roads.for_bbox((min(lon), min(lat), max(lon), max(lat)), settings)
    at = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
    box = shapely.box(grid.x0 + 8, grid.y0 + 8, grid.x0 + grid.side - 8, grid.y0 + grid.side - 8)
    beside = shapely.buffer(route, JOINS_M / 2)
    features = []
    for way in data["elements"]:
        tags = way.get("tags", {})
        kind = SIDE_ROADS.get(tags.get("highway", "").removesuffix("_link"))
        points = [at[n] for n in way.get("nodes", ()) if n in at]
        if way["type"] != "way" or kind is None or len(points) < 2 or tags.get("tunnel", "no") != "no":
            continue
        e, n = to_xy.transform(*np.array(points).T)
        line = shapely.LineString(np.column_stack([e, n]) - (frame.e0, frame.n0))
        gravel = section.surface_class(tags) not in (None, section.SEALED)
        one_way = tags.get("oneway") == "yes"
        for i, piece in enumerate(shapely.get_parts(shapely.difference(shapely.intersection(line, box), beside))):
            if piece.geom_type != "LineString" or piece.length < 5:
                continue
            nodes = _nodes(piece)
            for end, put in ((0, 0), (-1, len(nodes))):  # it meets the route in the middle, as the real one's centre line does
                p = shapely.Point(nodes[end])
                if route.distance(p) < JOINS_M:
                    nodes = np.insert(nodes, put if end == 0 else len(nodes), shapely.get_coordinates(
                        route.interpolate(route.project(p)))[0], axis=0)
            lanes = 1 if one_way else kind[0]
            name = f"road_{way['id']}_{i}"
            out.append(_decal_road(level, name, nodes, grid.height(land.top, nodes), kind[1], loose if gravel else seal, kind[2],
                                   lanes=lanes, one_way=one_way, over_objects=bool(land.over)))
            glon, glat = lonlat.transform(nodes[:, 0] + frame.e0, nodes[:, 1] + frame.n0)
            features.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
                [round(float(a), 7), round(float(b), 7)] for a, b in zip(glon, glat)]},
                "properties": {"osm_way": way["id"], "name": tags.get("name", ""), "highway": tags["highway"],
                               "width_m": kind[1], "license": "ODbL-1.0"}})
    return out, {"type": "FeatureCollection", "features": features}


# -- where a player starts, and the sky ----------------------------------------------------

def _spawns(c, sec, frame, title: str, ways: list[beamng_track.Way], pits: bool) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(object, its words, position, heading) of each place to start, the first the one a player gets unasked: where the
    ordinary track's car waits for the start, each way it's driven, then the `pits` of a race track, and the road's highest
    point."""
    xy, z = c["xy"] - (frame.e0, frame.n0), c["z"] - frame.h0
    ahead = np.column_stack([np.gradient(xy[:, 0]), np.gradient(xy[:, 1])])
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)

    def in_lane(i: int, back: bool) -> tuple[np.ndarray, np.ndarray]:
        d = -ahead[i] if back else ahead[i]
        half = min(sec["half_right" if back else "half_left"][i], WIDEST_HALF_M)
        return np.array([*(xy[i] + 0.45 * half * np.array([-d[1], d[0]])), z[i] + 0.3]), d

    def start(way: beamng_track.Way) -> tuple[np.ndarray, np.ndarray]:
        # A lap of streets starts in the middle of the road, where the traffic would meet it: here it's in its lane.
        at, faces = way.start
        i = int(np.hypot(*(xy - at[:2]).T).argmin())
        return way.start if pits or np.hypot(*(xy[i] - at[:2])) > MIDDLE_M else in_lane(i, ahead[i] @ faces[:2] < 0)

    out = [("spawns_default", title, *start(ways[0]))]
    out += [("spawns_end", f"{title}: {'the other way round' if way.closed else 'from the other end'}", *start(way)) for way in ways[1:2]]
    out += [("spawns_pits", f"{title}: the pits", *ways[0].pits)] if pits else []
    return [*out, ("spawns_top", f"{title}: the highest point", *in_lane(int(np.argmax(z)), False))]


def _night_lights(lamps: list) -> list[dict]:
    """A light under every street light's lens. The game turns them on at dusk and off at dawn (`nightLight`)."""
    return [{"class": "SpotLight", "name": f"street_light_{i}", "position": formats.rounded(at - (0, 0, 0.1)),
             "rotationMatrix": formats.DOWN, "nightLight": "1", "isEnabled": False, "intensity": LAMP_CD[kind.key],
             "nightIntensity": LAMP_CD[kind.key], "color": [*(float(c) for c in kind.colour.split(",")[:3]), 1],
             "range": kind.range_m, "innerAngle": LAMP_DEG[0], "outerAngle": LAMP_DEG[1], "castShadows": False}
            for i, (kind, at) in enumerate(lamps)]


def _sky(lat: float, lon: float) -> list[dict]:
    """A clear morning. Without `enableStartTimeFallBack` turned off, the game takes a quarter of a day off the start time."""
    return [{"class": "TimeOfDay", "name": "tod", "version": 2, "enableStartTimeFallBack": False, "startTime": 0.9, "time": 0.9,
             "play": False, "axisTilt": 23.44, "latitude": round(lat, 4), "longitude": round(lon, 4), "year": 2026,
             "month": 1, "day": 15, "celestialProfile": "earth"},
            {"class": "LevelInfo", "name": "theLevelInfo", "fogDensity": 0.0004, "fogAtmosphereHeight": 800, "visibleDistance": 30000,
             "nearClip": 0.1, "gravity": -9.80665, "globalEnviromentMap": "BNG_Sky_02_cubemap"},  # the game's own spelling, and sky
            {"class": "ScatterSky", "name": "sunsky"}]


# -- the level -----------------------------------------------------------------------------

def _notes(work: WorkDir, title: str) -> str:
    """The track's own sources and estimates, without what's only so in the other game."""
    text = next((work.root / track_stage.STAGE).glob("*/ATTRIBUTION.txt")).read_text(encoding="utf-8")
    kept = [ln for ln in text.splitlines()[1:] if not any(w in ln for w in ("CSP", "Custom Shaders Patch", "Kunos", "Assetto Corsa", "street light"))]
    return "\n".join([
        f"{title}: a level for BeamNG.drive, generated by mapcreator.", *kept,
        "side_roads.geojson holds the roads round the route, from OpenStreetMap, as they're drawn here and as the game's traffic "
        "uses them. It's available under the Open Database License (ODbL) 1.0 too.",
        "", "Nothing in this level is a file of the game's own. BeamNG.drive is a trademark of BeamNG GmbH, which has nothing to do with this level.", ""])


def build(work: WorkDir, settings: Settings, out: Path, name: str = "", picture: Path | None = None) -> dict:
    """The level of the finished track in `work`, as `out/<name>.zip`, with `picture` in the game's menu. Returns what it
    holds."""
    name = name or work.root.name
    level, stats = Level(name, out / "levels" / name), {}
    if level.root.exists():
        shutil.rmtree(level.root)
    centre = work.arrays(profile_stage.STAGE, "centreline.npz")
    sec = work.arrays(section_stage.STAGE, "section.npz")
    c = {k: centre[k] for k in ("s", "xy", "z", "heading")}
    scene, far = Scene.load(work.root / mesh_stage.STAGE), Scene.load(work.root / scenery_stage.STAGE)
    look = track_stage._grass_look(work)
    track_stage._match_far_ground([scene, far], look)
    _draw_ahead([scene, far])
    frame = scene.frame
    region = region_of(work)
    lon, lat = region.to_lonlat().transform(*c["xy"].mean(axis=0))
    title = track_stage._title(work.read_json("01_route", "runs.json"), name)

    grid = ground.fitting(c["xy"] - (frame.e0, frame.n0))
    log.info("terrain: %d squares of %g m a side", grid.size, grid.cell)
    land = _terrain(level, grid, region.elevation(settings) if grid.cell == 1 else None, scene, far)

    with tempfile.TemporaryDirectory() as scratch:
        added, ways = beamng_track.read(work, frame, {m.name for s in (scene, far) for m in s.meshes}, Path(scratch))
        # The trees an ordinary track leaves out: one whose trunk stands on the road, or that hides a sign, or in a farm's rows.
        no_trees = [(d["x"], d["z"]) for d in track_stage._drop_colliders_on_road([scene, far]) if d["what"] == "tree"]
        no_trees += track_stage._trees_crowding_signs(work, [scene, far])
        farms = track_stage._FarmGround(work, c, scene)
        no_trees += farms.drop_orchard_trees([scene, far])
        extras = [s for s in (farms.scene(sec, Path(scratch), stats), farms.car_parks(Path(scratch), stats),
                              farms.sports_grounds(Path(scratch), stats)) if s is not None]
        lamps = beamng_track.lamps(added)
        solid, small, marks, wide, water = [], [], [], [], []
        for s in (scene, far, added, *extras):
            for m in s.meshes:
                if not m.renderable or not m.visible or not len(m.triangles):
                    continue
                if m.name.startswith("WATER"):
                    water.append(_part(m, _mesh_material(level, s, s.materials[m.material])))
                elif m.name.startswith(WIDE) and not m.name.startswith(LID):
                    part = _part(m, f"{name}_{m.material}")
                    left, use = ground.beyond(grid, land.z, part), land.over.get(m.name)
                    if left is not None or (use is not None and use.any()):
                        _mesh_material(level, s, s.materials[m.material])
                    if left is not None:
                        wide.append(left)
                    if use is not None and use.any():
                        solid.append(ground.dipped(grid, land.z, part, use, land.ends))
                elif not m.name.startswith(LEFT_OUT):
                    part = _part(m, _mesh_material(level, s, s.materials[m.material]))
                    of_verge = s is scene and m.material == VERGE
                    kind = marks if m.name.startswith(MARKS) else small if m.name.startswith(NOT_FELT) or any(s is e for e in extras) else solid
                    kind.extend(_verge_parts(level, s, part, grid, land.beside, land.names) if of_verge else [part])
    roads, side_roads = _roads(level, settings, region, scene, c, sec, land)
    trees = _forest(level, work, scene, land, no_trees)
    cover = _grass(level, scene, look, land.names)
    spawns = _spawns(c, sec, frame, title, ways, any(m.name.startswith("1PITLANE") for m in scene.meshes))

    level.objects("terrain", [land.block])
    level.objects("sky_and_sun", _sky(lat, lon))
    level.objects("built", _statics(level, "built", solid, felt=True, px=SOLID_PX) + _statics(level, "marks", marks, felt=False, px=SOLID_PX)
                  + _statics(level, "small", small, felt=False, px=SMALL_PX))
    level.objects("far", _statics(level, "far", wide, felt=False, px=1, tile_m=20_000.0) + _statics(level, "water", water, felt=False, px=1, tile_m=2_000.0))
    level.objects("roads", roads)
    level.objects("street_lights", _night_lights(lamps))
    level.objects("vegetation", ([{"class": "Forest", "name": "theForest", "lodReflectScalar": 2}] if trees else []) + cover)
    level.objects("PlayerDropPoints", [
        {"class": "SpawnSphere", "name": n, "dataBlock": "SpawnSphereMarker", "position": formats.rounded(at),
         "rotationMatrix": formats.facing(d), "radius": 1, "sphereWeight": 1, "indoorWeight": 1, "outdoorWeight": 1}
        for n, _, at, d in spawns])
    groups = ("terrain", "sky_and_sun", "built", "far", "roads", "street_lights", "vegetation", "PlayerDropPoints")
    level.put("main/items.level.json", formats.lines([{"class": "SimGroup", "name": "MissionGroup", "persistentId": persistent_id(name)}]))
    level.put("main/MissionGroup/items.level.json", formats.lines(
        {"class": "SimGroup", "name": g, "persistentId": persistent_id(name, g), "__parent": "MissionGroup"} for g in groups))
    for folder, made in level.materials.items():
        level.put(f"{folder}/main.materials.json", formats.materials_json(made.values()))

    level.put("preview.png", _preview(work, picture))
    level.put("info.json", json.dumps({
        "title": title, "description": f"{c['s'][-1] / 1000:.1f} km of a real road, made from open data.", "authors": "mapcreator",
        "size": [int(grid.side), int(grid.side)], "previews": ["preview.png"], "defaultSpawnPointName": "spawns_default",
        "spawnPoints": [{"translationId": words, "description": words, "objectname": n, "preview": "preview.png"} for n, words, *_ in spawns],
        "roadRules": {"rightHandDrive": True, "turnOnRed": False}, "supportsTraffic": True, "supportsTimeOfDay": True,
        "country": "New Zealand" if region.key == "nz" else "Australia", "region": "asiaPacific",  # the game picks its traffic's cars by the region
        "biome": "Temperate", "roads": "Rural", "suitablefor": "Cruising", "features": "",
        "localUnits": "metric"}, indent=1))
    level.put("ATTRIBUTION.txt", _notes(work, title))
    level.put("side_roads.geojson", json.dumps(side_roads))
    level.put("centreline.geojson", next((work.root / track_stage.STAGE).glob("*/centreline.geojson")).read_bytes())

    zip_path = _zipped(level, out / f"{name}.zip")
    return stats | {"level": name, "terrain": [grid.size, grid.cell], "ground": land.names, "trees": trees, "roads": len(roads),
                    "shapes": sum(f.endswith(".dae") for f in level.files), "files": len(level.files),
                    "zip_mb": round(zip_path.stat().st_size / 1e6, 1)}


def region_of(work: WorkDir) -> regions.Region:
    """The region the track was built in, from its own route."""
    line = work.read_json("01_route", "route.geojson")["features"][0]["geometry"]["coordinates"]
    return regions.same_region([line[0][:2], line[-1][:2]])


def _preview(work: WorkDir, picture: Path | None) -> bytes:
    """`picture`, or without one the ordinary track's own preview."""
    path = picture or next((work.root / track_stage.STAGE).glob("*/ui/**/preview.png"))
    with Image.open(path) as im:
        return formats.png(im.convert("RGB"))


def _zipped(level: Level, path: Path) -> Path:
    """The level as the zip a player puts in the game's mods folder."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for local in sorted(level.files):
            z.write(level.root / local, f"levels/{level.name}/{local}")
    return path
